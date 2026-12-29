"""Stage 3 Step 1: Unified Semantic Ablation + Standard Multi-Access Baselines (train-only).

Frozen physical layer: Scheme C (microMix, 4 GHz / 20 MHz ref, 2.261 mW/RB, 9 dB NF,
UMi LOS/NLOS + shadowing), 5-slot block fading, err=0.02, non-ideal SIC residual=1e-4 (40 dB).

Part A — Standard Multi-Access Baselines (graded semantic + feedback):
  OMA-TDMA, SDMA, NOMA-2U (2-user paired PD-NOMA with optimized pairing, beam, order & power),
  Common, Switch (internal mechanism ablation ruler), RSMA.
  Logs actual sent/delivered common vs private bits, outage counts, and cross-stream completed records.

Part B — Semantic Representation, Importance & Feedback Ablations (under RSMA):
  Full-2D-Pts, Box-Only, Hull-Only, Graded-FB (main), Dist-Only, ET-NoRel, No-Feedback.
  Logs meanIoU, critIoU (CPA<=15m / rel>=0.5), sent/delivered bits, box/hull completed counts,
  and estimated uplink feedback bits per car.

Never touches val or test splits.
Run: python -u -B -m downlink.stage3_unified_ablation [--all]
"""
import sys, json, time
from unittest.mock import patch
import numpy as np
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from . import audit_radio as ar
from .joint_screen import phy, score
from .open_budget import HEADER
from .stage2_joint_eval import make_block_fading_slots, build_extra_mixed_candidates


def build_noma_candidates(g, H, err, rng_seed, res, alpha_grid=(0.55, 0.65, 0.75, 0.85, 0.90, 0.95)):
    """Build 2-user paired power-domain NOMA candidates (mode='N').
    Optimizes over: unordered pair (i, j), decoding order (weak=w, strong=s),
    shared single beam in {MRT_w, MRT_s, sum_MRT, dom_eig}, and weak-user power alpha.
    Strong user MUST decode weak user's message via SIC before decoding its own.
    Uses exact same posterior samples S and lower 10th-percentile rate rule as RSMA.
    """
    n = len(g)
    h, var, S = ar.posterior(g, H, err, np.random.default_rng(rng_seed))
    if n < 2:
        # Degenerate 1-user fallback: MRT single-user private beam
        w0 = h[0].conj() / max(np.linalg.norm(h[0]), 1e-20) * np.sqrt(phy.PT)
        gain = abs(S[:, 0] @ w0) ** 2
        r = 144.0 * np.log2(1.0 + gain / ar.N)
        c = float(np.quantile(r, 0.1, method='lower'))
        cap = np.zeros((1, 1, 2))
        cap[0, 0, 1] = c
        return [{'mode': 'N', 'ids': [0], 'weak': 0, 'strong': 0, 'alpha': 0.0,
                 'cap': cap[0], 'w': w0, 'single': True}]

    alphas = np.array(alpha_grid, dtype=float)
    meta = []
    # Precompute unit beams for each pair
    for i in range(n):
        for j in range(i + 1, n):
            hi, hj = h[i], h[j]
            bi = hi.conj() / max(np.linalg.norm(hi), 1e-20)
            bj = hj.conj() / max(np.linalg.norm(hj), 1e-20)
            bs = bi + bj
            bs = bs / max(np.linalg.norm(bs), 1e-20)
            H2 = np.vstack([hi, hj])
            be = np.linalg.eigh(H2.conj().T @ H2)[1][:, -1]
            beams = [bi, bj, bs, be]
            for w_idx, s_idx in ((i, j), (j, i)):
                best = None
                for bm in beams:
                    g_w = abs(S[:, w_idx] @ bm) ** 2 * phy.PT  # (M,)
                    g_s = abs(S[:, s_idx] @ bm) ** 2 * phy.PT  # (M,)
                    # Vectorized across alpha_grid: (A, M)
                    pw = alphas[:, None]
                    ps = (1.0 - alphas)[:, None]
                    r_ww = 144.0 * np.log2(1.0 + pw * g_w[None] / (ar.N + ps * g_w[None]))
                    r_ws = 144.0 * np.log2(1.0 + pw * g_s[None] / (ar.N + ps * g_s[None]))
                    r_w_eff = np.minimum(r_ww, r_ws)
                    r_s = 144.0 * np.log2(1.0 + ps * g_s[None] / (ar.N + res * pw * g_s[None]))
                    cw = np.quantile(r_w_eff, 0.1, axis=1, method='lower')
                    cs = np.quantile(r_s, 0.1, axis=1, method='lower')
                    ok = (r_ww >= cw[:, None]) & (r_ws >= cw[:, None])
                    good = (cw[:, None] * ok + cs[:, None] * ok * (r_s >= cs[:, None])).mean(axis=1)
                    k_best = int(np.argmax(good))
                    cand = (float(good[k_best]), float(alphas[k_best]), float(cw[k_best]), float(cs[k_best]), bm)
                    if best is None or cand[0] > best[0]:
                        best = cand
                _, a_best, cw_b, cs_b, bm_b = best
                cap = np.zeros((n, 2))
                # Map weak user's rate into common-like slot 0 (checked for both users in SIC)
                # and strong user's private rate into slot 1.
                cap[w_idx, 0] = cw_b
                cap[s_idx, 0] = cw_b
                cap[s_idx, 1] = cs_b
                meta.append({
                    'mode': 'N', 'ids': [w_idx, s_idx], 'weak': w_idx, 'strong': s_idx,
                    'alpha': a_best, 'cap': cap, 'w': bm_b * np.sqrt(phy.PT), 'single': False,
                })
    return meta


def noma_actual_rates(G, nc, res):
    """Compute actual rates against true channel G for a NOMA candidate."""
    if nc['single']:
        g0 = abs(G[0] @ nc['w']) ** 2
        r0 = float(144.0 * np.log2(1.0 + g0 / ar.N))
        return {'r_ww': 0.0, 'r_ws': 0.0, 'r_s': r0}
    w_idx, s_idx = nc['weak'], nc['strong']
    a = nc['alpha']
    gw = abs(G[w_idx] @ nc['w']) ** 2
    gs = abs(G[s_idx] @ nc['w']) ** 2
    r_ww = float(144.0 * np.log2(1.0 + a * gw / (ar.N + (1.0 - a) * gw)))
    r_ws = float(144.0 * np.log2(1.0 + a * gs / (ar.N + (1.0 - a) * gs)))
    r_s = float(144.0 * np.log2(1.0 + (1.0 - a) * gs / (ar.N + res * a * gs)))
    return {'r_ww': r_ww, 'r_ws': r_ws, 'r_s': r_s}


def build_orders_custom(group, done, parts, levels, sem_mode):
    """Build sorted packet orders for common stream (index 0) and each private user (index i+1).
    sem_mode in {'feedback', 'norel', 'dist', 'nofb', 'full', 'box', 'hull'}.
    """
    from collections import defaultdict
    public = defaultdict(list)
    private = [[] for _ in group]
    for i, s in enumerate(group):
        for k, o in s['o'].items():
            old = done[i].get(k, 0)
            for j in levels:
                if j <= old:
                    continue
                eff_j = 2 if j == 3 else j
                eff_old = 2 if old == 3 else old
                if sem_mode == 'dist':
                    # Rank strictly by inverse distance to vehicle.
                    gain = 1.0 / (float(o['f'][4]) + 1.0)
                elif sem_mode == 'norel':
                    gain = float(o['feedback'][eff_j] - o['feedback'][eff_old])
                elif sem_mode == 'nofb':
                    gain = float((o['base'][eff_j] - o['base'][eff_old]) * o['rel'])
                else:
                    gain = float((o['feedback'][eff_j] - o['feedback'][eff_old]) * o['rel'])
                if gain <= 0:
                    continue
                # Full 2D point cloud: 2B header + 4B per raw RSU point (int16 x, y)
                base_bits = (16 + 32 * int(o['f'][0])) if j == 3 else int(o['c'][j])
                left = base_bits - parts[i].get((k, j), 0)
                if left <= 0:
                    continue
                key = (k, j, left)
                public[key].append((i, gain))
                private[i].append((key, [(i, gain)]))

    def rank(item):
        return -sum(g for _, g in item[1]) / (item[0][2] + HEADER)

    return [sorted(public.items(), key=rank)] + [sorted(p, key=rank) for p in private]


def select_rsma_action(group, state, cands, pol, levels, sem_mode):
    """Select best feasible RSMA/SDMA/Common/Switch/OMA action with exact delivered-stream tracking."""
    done, parts = state
    orders = build_orders_custom(group, done, parts, levels, sem_mode)
    best = None
    for mode, ids, cap, idx in cands:
        if pol == 'OMA':
            if not (mode == 'P' and len(ids) == 1):
                continue
        elif mode not in pol:
            continue
        if any(not orders[u + 1] for u in ids):
            continue
        used = {}
        packets = []
        gain = progress = 0.0
        joint = False
        ok_cand = True
        for i in [-1] + ids:
            c_bits = cap[:, 0].min() if i < 0 else cap[i, 1]
            room = start = int(c_bits) // 8 * 8
            items = []
            for (k, j, left), users in orders[i + 1]:
                if room <= HEADER:
                    break
                if i < 0:
                    users = [(u, g_v) for u, g_v in users if (u, k) not in used]
                    if not users:
                        continue
                prior = used.get((i, k))
                if prior:
                    if prior[0] != j or prior[1] >= left:
                        continue
                    left -= prior[1]
                    joint = True
                take = min(left, room - HEADER)
                room -= HEADER + take
                for u, g_v in users:
                    used[u, k] = (j, take)
                    items.append((u, k, j, take, left))
                    if take == left:
                        gain += g_v
                    else:
                        progress += take
            if not items and (i >= 0 or mode != 'P'):
                ok_cand = False
                break
            packets.append((start - room, items, i < 0))
        if not ok_cand:
            continue
        key = (gain, progress)
        if best is None or key > best[0]:
            best = (key, packets, idx, (mode == 'M', joint, mode))
    return best


def select_noma_action(group, state, noma_cands, levels, sem_mode):
    """Select best feasible 2-user PD-NOMA action."""
    done, parts = state
    orders = build_orders_custom(group, done, parts, levels, sem_mode)
    best = None
    for idx, nc in enumerate(noma_cands):
        if nc['single']:
            u = nc['strong']
            if not orders[u + 1]:
                continue
            cap_bits = nc['cap'][0, 1]
            room = start = int(cap_bits) // 8 * 8
            items = []
            gain = progress = 0.0
            for (k, j, left), users in orders[u + 1]:
                if room <= HEADER:
                    break
                take = min(left, room - HEADER)
                room -= HEADER + take
                items.append((u, k, j, take, left))
                gain += users[0][1] if take == left else 0.0
                progress += 0.0 if take == left else take
            if not items:
                continue
            key = (gain, progress)
            if best is None or key > best[0]:
                best = (key, [(0, [], True), (start - room, items, False)], idx)
            continue

        w_u, s_u = nc['weak'], nc['strong']
        if not orders[w_u + 1] or not orders[s_u + 1]:
            continue
        gain = progress = 0.0
        used = {}
        packets = []
        ok_cand = True
        for is_weak, u in ((True, w_u), (False, s_u)):
            c_bits = nc['cap'][w_u, 0] if is_weak else nc['cap'][s_u, 1]
            room = start = int(c_bits) // 8 * 8
            items = []
            for (k, j, left), users in orders[u + 1]:
                if room <= HEADER:
                    break
                if (u, k) in used:
                    continue
                take = min(left, room - HEADER)
                room -= HEADER + take
                used[u, k] = (j, take)
                items.append((u, k, j, take, left))
                gain += users[0][1] if take == left else 0.0
                progress += 0.0 if take == left else take
            if not items:
                ok_cand = False
                break
            packets.append((start - room, items, is_weak))
        if not ok_cand:
            continue
        key = (gain, progress)
        if best is None or key > best[0]:
            best = (key, packets, idx)
    return best


def step_rsma_tracked(state, packets, actual_r, stream_origin):
    """Apply RSMA/SDMA/Common/Switch/OMA packets and return detailed delivery stats."""
    done = [d.copy() for d in state[0]]
    parts = [p.copy() for p in state[1]]
    orig = [o.copy() for o in stream_origin]
    sent_c = sent_p = deliv_c = deliv_p = 0
    out_c = out_p = 0
    cross_done = box_done = hull_done = 0

    c_size = packets[0][0]
    for idx, (size, items, is_c) in enumerate(packets):
        if size <= 0 or not items:
            continue
        if is_c:
            sent_c += size
            # Common stream delivered to intended users who decode c_size
            # Track packet-level delivery (per-recipient outage check)
            users_in_pkt = sorted({it[0] for it in items})
            ok_users = [u for u in users_in_pkt if c_size <= actual_r[u, 0]]
            if len(ok_users) < len(users_in_pkt):
                out_c += 1
            if ok_users:
                deliv_c += size
        else:
            sent_p += size
            u0 = items[0][0]
            if c_size <= actual_r[u0, 0] and size <= actual_r[u0, 1]:
                deliv_p += size
            else:
                out_p += 1

        for u, k, j, take, left in items:
            if c_size > actual_r[u, 0] or (not is_c and size > actual_r[u, 1]):
                continue
            if take == left:
                prev_tag = orig[u].get((k, j), 0)
                cur_tag = prev_tag | (1 if is_c else 2)
                if cur_tag == 3:
                    cross_done += 1
                done[u][k] = j
                orig[u].pop((k, j), None)
                if j == 1:
                    box_done += 1
                elif j in (2, 3):
                    hull_done += 1
            else:
                parts[u][k, j] = parts[u].get((k, j), 0) + take
                orig[u][k, j] = orig[u].get((k, j), 0) | (1 if is_c else 2)

    return (done, parts), orig, dict(
        sent_c=sent_c, sent_p=sent_p, deliv_c=deliv_c, deliv_p=deliv_p,
        out_c=out_c, out_p=out_p, cross_done=cross_done,
        box_done=box_done, hull_done=hull_done,
    )


def step_noma_tracked(state, packets, nc, act_r):
    """Apply 2-user PD-NOMA packets with explicit SIC check at strong user."""
    done = [d.copy() for d in state[0]]
    parts = [p.copy() for p in state[1]]
    sent_c = sent_p = deliv_c = deliv_p = out_c = out_p = 0
    box_done = hull_done = 0

    if nc['single']:
        size, items, _ = packets[1]
        sent_p += size
        if size <= act_r['r_s']:
            deliv_p += size
            for u, k, j, take, left in items:
                if take == left:
                    done[u][k] = j
                    box_done += int(j == 1)
                    hull_done += int(j in (2, 3))
                else:
                    parts[u][k, j] = parts[u].get((k, j), 0) + take
        else:
            out_p += 1
        return (done, parts), dict(
            sent_c=0, sent_p=sent_p, deliv_c=0, deliv_p=deliv_p,
            out_c=0, out_p=out_p, cross_done=0, box_done=box_done, hull_done=hull_done,
        )

    w_size, w_items, _ = packets[0]
    s_size, s_items, _ = packets[1]
    sent_p += w_size + s_size
    w_ok = w_size <= act_r['r_ww']
    s_sic_ok = w_size <= act_r['r_ws']
    s_ok = s_sic_ok and (s_size <= act_r['r_s'])
    if w_ok:
        deliv_p += w_size
        for u, k, j, take, left in w_items:
            if take == left:
                done[u][k] = j
                box_done += int(j == 1)
                hull_done += int(j in (2, 3))
            else:
                parts[u][k, j] = parts[u].get((k, j), 0) + take
    else:
        out_p += 1
    if s_ok:
        deliv_p += s_size
        for u, k, j, take, left in s_items:
            if take == left:
                done[u][k] = j
                box_done += int(j == 1)
                hull_done += int(j in (2, 3))
            else:
                parts[u][k, j] = parts[u].get((k, j), 0) + take
    else:
        out_p += 1
    return (done, parts), dict(
        sent_c=0, sent_p=sent_p, deliv_c=0, deliv_p=deliv_p,
        out_c=0, out_p=out_p, cross_done=0, box_done=box_done, hull_done=hull_done,
    )


def score_car(s, ch):
    """Return (standard_iou, critical_iou_or_none) using rel>=0.5 (CPA<=15m) mask."""
    q = s['b'].copy()
    crit_mask = np.zeros_like(s['g'])
    for k, o in s['o'].items():
        lvl = ch.get(k, 0)
        eff_lvl = 2 if lvl == 3 else lvl
        q[o['m'][eff_lvl]] = True
        if o['rel'] >= 0.5:
            crit_mask[o['m'][2]] = True
    std_iou = float((q & s['g']).sum() / max(1, (q | s['g']).sum()))
    if crit_mask.any():
        qg = q & crit_mask
        gg = s['g'] & crit_mask
        crit_iou = float((qg & gg).sum() / max(1, (qg | gg).sum()))
    else:
        crit_iou = None
    return std_iou, crit_iou


def run_snapshot(g, pt, fc, mix, err, res):
    sc, fr = g[0]['sc'], g[0]['fr']
    ma_specs = [
        ('OMA-TDMA', 'OMA'),
        ('SDMA', 'P'),
        ('NOMA-2U', 'N'),
        ('Common', 'C'),
        ('Switch', 'CP'),
        ('RSMA', 'CPM'),
    ]
    sem_specs = [
        ('Full-2D-Pts', (3,), 'full'),
        ('Box-Only', (1,), 'box'),
        ('Hull-Only', (2,), 'hull'),
        ('Graded-FB', (1, 2), 'feedback'),
        ('Dist-Only', (1, 2), 'dist'),
        ('ET-NoRel', (1, 2), 'norel'),
        ('No-Feedback', (1, 2), 'nofb'),
    ]

    all_keys = [('MA', t) for t, _ in ma_specs] + [('SEM', t) for t, _, _ in sem_specs]
    states = {k: ([{} for _ in g], [{} for _ in g]) for k in all_keys}
    origins = {k: [{} for _ in g] for k in all_keys}
    slot_std = {k: [] for k in all_keys}
    slot_crit = {k: [] for k in all_keys}
    stats = {k: dict(sent_c=0, sent_p=0, deliv_c=0, deliv_p=0, out_c=0, out_p=0,
                     cross_done=0, box_done=0, hull_done=0) for k in all_keys}
    alpha_grid = [0.5, 0.75, 0.85, 0.90, 0.95, 0.97, 0.985, 0.99]

    with patch.object(phy, 'PT', pt), patch.object(ar, 'N', 180000 * 10**(-19.5)):
        los, dist, slot_draws = make_block_fading_slots(g, sc, fr, mix, fc, err, n_slots=5)
        for slot in range(5):
            H, G, post = slot_draws[slot]
            rng_seed = [73, sc, fr] if not slot else [73, sc, fr, slot]
            with patch.object(ar, 'posterior', post):
                p_ref, _, cap_ref, W_ref = ar.plan(g, H, err, rng_seed, refine=True, residual=res)
                p_ext, cap_ext, W_ext = build_extra_mixed_candidates(g, H, err, rng_seed, res, alpha_grid)
                noma_cands = build_noma_candidates(g, H, err, rng_seed, res)

                p = np.vstack([p_ref, p_ext])
                cap = np.vstack([cap_ref, cap_ext])
                W = np.vstack([W_ref, W_ext])
                actual = ar.rates(G[None], W, res)[0]
                cands = []
                for i, powr in enumerate(p):
                    ids = np.flatnonzero(powr[1:] > 0).tolist()
                    mode = 'C' if not ids else ('P' if powr[0] == 0 else 'M')
                    cands.append((mode, ids, cap[i], i))

                # Part A: MA baselines
                for tag, pol in ma_specs:
                    key = ('MA', tag)
                    if pol == 'N':
                        act = select_noma_action(g, states[key], noma_cands, (1, 2), 'feedback')
                        if act:
                            _, pkts, idx = act
                            nc = noma_cands[idx]
                            act_r = noma_actual_rates(G, nc, res)
                            states[key], st = step_noma_tracked(states[key], pkts, nc, act_r)
                            for sk, sv in st.items():
                                stats[key][sk] += sv
                    else:
                        pol_use = 'P' if pol == 'OMA' else pol
                        # Pass 'OMA' filter through select_rsma_action
                        act = select_rsma_action(g, states[key], cands, pol if pol == 'OMA' else pol_use, (1, 2), 'feedback')
                        if act:
                            _, pkts, idx, _ = act
                            states[key], origins[key], st = step_rsma_tracked(states[key], pkts, actual[idx], origins[key])
                            for sk, sv in st.items():
                                stats[key][sk] += sv
                    sc_pairs = [score_car(s, d) for s, d in zip(g, states[key][0])]
                    slot_std[key].append([x[0] for x in sc_pairs])
                    cvals = [x[1] for x in sc_pairs if x[1] is not None]
                    slot_crit[key].append(float(np.mean(cvals)) if cvals else None)

                # Part B: Semantic ablations under RSMA
                for tag, levels, sem_mode in sem_specs:
                    key = ('SEM', tag)
                    act = select_rsma_action(g, states[key], cands, 'CPM', levels, sem_mode)
                    if act:
                        _, pkts, idx, _ = act
                        states[key], origins[key], st = step_rsma_tracked(states[key], pkts, actual[idx], origins[key])
                        for sk, sv in st.items():
                            stats[key][sk] += sv
                    sc_pairs = [score_car(s, d) for s, d in zip(g, states[key][0])]
                    slot_std[key].append([x[0] for x in sc_pairs])
                    cvals = [x[1] for x in sc_pairs if x[1] is not None]
                    slot_crit[key].append(float(np.mean(cvals)) if cvals else None)

    fb_bits_per_car = float(np.mean([20 * len(s['o']) for s in g]))
    out = {'sc': sc, 'fr': fr, 'fb_bits_per_car': fb_bits_per_car, 'MA': {}, 'SEM': {}}
    for grp, tag in all_keys:
        arr = np.array(slot_std[(grp, tag)])  # (5, K)
        cv = [x for x in slot_crit[(grp, tag)] if x is not None]
        out[grp][tag] = dict(
            slot_mean=arr.mean(axis=1).tolist(),
            overall=float(arr.mean()),
            crit_mean=float(np.mean(cv)) if cv else None,
            car_mean=arr.mean(axis=0).tolist(),
            stats=stats[(grp, tag)],
        )
    return out


def paired_ci(vals_a, vals_b):
    diff = np.array(vals_a) - np.array(vals_b)
    m = float(diff.mean())
    if len(diff) < 2:
        return m, m, m, int((diff > 0).sum()), len(diff)
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    h = float(student_t.ppf(0.975, len(diff) - 1) * se)
    return m, m - h, m + h, int((diff > 0).sum()), len(diff)


def format_report(records, sc_list):
    lines = []
    lines.append(f"Stage 3 Step 1 — Unified MA Baselines & Semantic Ablations (microMix, 40 dB SIC, {len(records)} snaps / {len(sc_list)} train scenes)")
    lines.append("\n=== Part A: Multiple-Access Baselines (graded semantic + feedback) ===")
    lines.append(f"{'policy':10s} | {'meanIoU':8s} | {'s1':5s} {'s2':5s} {'s3':5s} {'s4':5s} {'s5':5s} | {'P10':5s} | {'sentC/P':11s} | {'dlvC/P':11s} | {'dlvC%':6s} | {'cross':5s} | {'outC/P':7s}")

    ma_tags = ['OMA-TDMA', 'SDMA', 'NOMA-2U', 'Common', 'Switch', 'RSMA']
    ma_sc = {}
    for tag in ma_tags:
        smat = np.array([r['MA'][tag]['slot_mean'] for r in records]) * 100
        car_all = np.concatenate([np.array(r['MA'][tag]['car_mean']) for r in records]) * 100
        sc_b = np.mean([r['MA'][tag]['stats']['sent_c'] for r in records])
        sp_b = np.mean([r['MA'][tag]['stats']['sent_p'] for r in records])
        dc_b = np.mean([r['MA'][tag]['stats']['deliv_c'] for r in records])
        dp_b = np.mean([r['MA'][tag]['stats']['deliv_p'] for r in records])
        dc_pct = 100.0 * dc_b / max(1.0, dc_b + dp_b)
        cross = sum(r['MA'][tag]['stats']['cross_done'] for r in records)
        oc = sum(r['MA'][tag]['stats']['out_c'] for r in records)
        op = sum(r['MA'][tag]['stats']['out_p'] for r in records)
        lines.append(
            f"{tag:10s} | {smat.mean():7.3f}% | "
            f"{smat[:,0].mean():5.2f} {smat[:,1].mean():5.2f} {smat[:,2].mean():5.2f} {smat[:,3].mean():5.2f} {smat[:,4].mean():5.2f} | "
            f"{np.percentile(car_all,10):5.2f} | "
            f"{sc_b:5.0f}/{sp_b:<5.0f} | {dc_b:5.0f}/{dp_b:<5.0f} | {dc_pct:5.1f}% | {cross:5d} | {oc:3d}/{op:<3d}"
        )
        ma_sc[tag] = [np.mean([r['MA'][tag]['overall'] * 100 for r in records if r['sc'] == sc]) for sc in sc_list]

    lines.append("\n  Paired diffs vs RSMA (scene-level 95% CI):")
    for ref in ['OMA-TDMA', 'SDMA', 'NOMA-2U', 'Common', 'Switch']:
        m, lo, hi, w, tot = paired_ci(ma_sc['RSMA'], ma_sc[ref])
        lines.append(f"    RSMA - {ref:8s}: {m:+.3f} pp  95% CI [{lo:+.3f}, {hi:+.3f}]  (win={w}/{tot})")
    lines.append("  (Notes: OMA-TDMA is 1-user subset of SDMA; NOMA-2U is 2-user paired PD-NOMA with SIC check; Switch is internal mechanism ablation)")

    lines.append("\n=== Part B: Semantic Representation, Feature Importance & Feedback Ablations (under RSMA) ===")
    lines.append(f"{'variant':12s} | {'meanIoU':8s} | {'critIoU':8s} | {'s1':5s} {'s2':5s} {'s3':5s} {'s4':5s} {'s5':5s} | {'sent/sn':7s} | {'dlv/sn':7s} | {'box/hull':9s} | {'fb/car':6s}")
    sem_tags = ['Full-2D-Pts', 'Box-Only', 'Hull-Only', 'Graded-FB', 'Dist-Only', 'ET-NoRel', 'No-Feedback']
    sem_sc = {}
    fb_avg = float(np.mean([r['fb_bits_per_car'] for r in records]))
    for tag in sem_tags:
        smat = np.array([r['SEM'][tag]['slot_mean'] for r in records]) * 100
        cvals = [r['SEM'][tag]['crit_mean'] * 100 for r in records if r['SEM'][tag]['crit_mean'] is not None]
        crit_s = f"{np.mean(cvals):7.3f}%" if cvals else "    N/A "
        sent = np.mean([r['SEM'][tag]['stats']['sent_c'] + r['SEM'][tag]['stats']['sent_p'] for r in records])
        dlv = np.mean([r['SEM'][tag]['stats']['deliv_c'] + r['SEM'][tag]['stats']['deliv_p'] for r in records])
        bd = sum(r['SEM'][tag]['stats']['box_done'] for r in records)
        hd = sum(r['SEM'][tag]['stats']['hull_done'] for r in records)
        fb = 0.0 if tag == 'No-Feedback' else fb_avg
        lines.append(
            f"{tag:12s} | {smat.mean():7.3f}% | {crit_s} | "
            f"{smat[:,0].mean():5.2f} {smat[:,1].mean():5.2f} {smat[:,2].mean():5.2f} {smat[:,3].mean():5.2f} {smat[:,4].mean():5.2f} | "
            f"{sent:7.0f} | {dlv:7.0f} | {bd:4d}/{hd:<4d} | {fb:5.0f}b"
        )
        sem_sc[tag] = [np.mean([r['SEM'][tag]['overall'] * 100 for r in records if r['sc'] == sc]) for sc in sc_list]

    lines.append("\n  Paired diffs vs Graded-FB (scene-level 95% CI):")
    for ref in ['Full-2D-Pts', 'Box-Only', 'Hull-Only', 'Dist-Only', 'ET-NoRel', 'No-Feedback']:
        m, lo, hi, w, tot = paired_ci(sem_sc['Graded-FB'], sem_sc[ref])
        lines.append(f"    Graded-FB - {ref:11s}: {m:+.3f} pp  95% CI [{lo:+.3f}, {hi:+.3f}]  (win={w}/{tot})")
    lines.append("  (Notes: critIoU restricts pixels to union of objects with rel>=0.5 [CPA<=15m within 2s]; Full-2D-Pts uses 16+32*len(h) bits; fb/car=20*#objs)")
    return "\n".join(lines)


def main():
    use_all = '--all' in sys.argv
    groups = ar.demand()
    sc_all = sorted({g[0]['sc'] for g in groups})
    sc_use = sc_all if use_all else sc_all[:5]
    groups = [g for g in groups if g[0]['sc'] in sc_use]
    t0 = time.perf_counter()
    print(f"Running Stage 3 Step 1 on {len(groups)} snapshots / {len(sc_use)} scenes ...", flush=True)
    pt, fc, mix, err, res = 10**(-0.6) * 0.009, 4.0, True, 0.02, 1e-4
    records = []
    for i, g in enumerate(groups, 1):
        records.append(run_snapshot(g, pt, fc, mix, err, res))
        if i % 15 == 0 or i == len(groups):
            print(f"  progress {i}/{len(groups)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    txt = format_report(records, sc_use)
    print("\n" + txt, flush=True)
    (ar.OUT / 'stage3_step1_summary.txt').write_text(txt, encoding='utf-8')
    (ar.OUT / 'stage3_step1_results.json').write_text(json.dumps(records), encoding='utf-8')
    print(f"\nSaved to {ar.OUT / 'stage3_step1_summary.txt'} and stage3_step1_results.json", flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
