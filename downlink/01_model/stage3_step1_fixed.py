"""Stage 3 Step 1 (fixed v2, train-only): Unified MA Baselines & Semantic Ablations.

Fixes all 5 verified audit issues from v1:
  1. Independent critical-zone metric (near15mIoU): 3-15m ego near-field ring ONLY,
     zero dependence on predicted masks o['m'][2] or any semantic representation.
  2. Lossless-compressed Full-2D-Pts baseline: reuses evaluate.py's exact 5cm quantized,
     lexsorted, delta-encoded, zlib(9) codec (o['c'][4]) and decoded/fused mask (o['m'][4]).
  3. Three-tier delivery accounting:
       - sentC/P: air-interface transmitted bits (incl. headers)
       - rxC/P  : payload bits actually decoded by their intended recipient(s)
       - effC/P : payload bits belonging to COMPLETED semantic records at intended recipients
     Plus splits cross-stream completions into same-slot vs cross-slot.
  4. Fair 2-user paired PD-NOMA: includes 1-user MRT fallback for EVERY car in every scene
     and retains all alpha power splits per (pair, order, best_beam) for semantic selection.
  5. Dist-Only marginal value: level_frac={0:0.0, 1:0.5, 2:1.0} so box->hull upgrades
     never double-count distance utility.

Also completes the 2x2 {FB, NoFB} x {Rel, NoRel} ablation and evaluates Part A MA baselines
under the clean main-system candidate (Graded-NoFB: zero extra vehicle point-count feedback).

Frozen physical layer: Scheme C (microMix, 4 GHz / 20 MHz ref, 2.261 mW/RB, 9 dB NF,
UMi LOS/NLOS + shadowing), 5-slot block fading, err=0.02, non-ideal SIC residual=1e-4 (40 dB).
Never touches val or test splits.
Run: python -u -B -m downlink.stage3_step1_fixed
"""
import json, time, collections
from unittest.mock import patch
import numpy as np
from scipy.stats import t as student_t
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from . import audit_radio as ar
from . import evaluate as ev
from .joint_screen import ROOT, load, phy, score
from .open_budget import HEADER
from .stage2_joint_eval import make_block_fading_slots, build_extra_mixed_candidates


def load_demand_with_full_codec():
    """Load the 24 train audit scenes with evaluate.py's exact zlib full-point codec (level 4).
    Fit ExtraTrees on FIT={15,26,39} and return the 21 eval train scenes.
    """
    m = json.loads((ROOT / 'tmp_motion_audit.json').read_text())
    sc_ids = sorted({int(k.split('/')[0]) for k in m if not k.startswith('fix/')})
    # Keep exact 24 audit train scenes (3 FIT + 21 eval)
    data = load([('train', i) for i in sc_ids], codec=ev.codec)
    # Group into snapshots in exact order
    by_key = collections.defaultdict(list)
    for s in data:
        by_key[(s['sc'], s['fr'])].append(s)
    groups = [by_key[k] for k in sorted(by_key)]

    X, Y, obs, train_mask = [], [], [], []
    for g in groups:
        key = f"{g[0]['sc']}/{g[0]['fr']}"
        for s, car_id in zip(g, m[key], strict=True):
            s['car'] = car_id
            fix_k = f"fix/{key}/{car_id}"
            if fix_k in m:
                s['xy'] = np.array(m[fix_k])
            ch = dict.fromkeys(s['o'], 1)
            for k, o in s['o'].items():
                d, v = m[f"{key}/{car_id}/{k}"]
                v = np.zeros(2) if v is None else np.array(v)
                t = np.clip(-np.dot(d, v) / max(v @ v, 1e-9), 0, 2)
                r = np.linalg.norm(d + t * v)
                o['rel'] = max(0.0, 1.0 - r / 30.0)
                o['bin'] = int(np.searchsorted([1, 3, 5, 10, 20, 50], o['f'][6], side='right'))
                X.append(o['f'][:6] + [o['bin']])
                is_fit = s['sc'] in ar.FIT
                train_mask.append(is_fit)
                if is_fit:
                    # Predict delta IoU for levels [0, 1(box), 2(hull), 4(full_zlib)]
                    y = np.array([score(s, ch | {k: j}) for j in (0, 1, 2, 4)])
                    Y.append(y - y[0])
                obs.append(o)

    X_arr = np.array(X)
    Y_arr = np.array(Y)
    tr = np.array(train_mask, bool)
    for name, ncol in (('base', 6), ('feedback', 7)):
        model = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=8, random_state=0).fit(X_arr[tr, :ncol], Y_arr)
        for o, pred in zip(obs, model.predict(X_arr[:, :ncol])):
            # Store dict mapping level -> predicted delta IoU
            o[name] = {0: 0.0, 1: float(pred[1]), 2: float(pred[2]), 4: float(pred[3])}
    return [g for g in groups if g[0]['sc'] not in ar.FIT]


def make_near15m_mask():
    """Representation-independent 3-15m ego near-field ring mask within flattened 256x256 pixels."""
    x, y = np.meshgrid((np.arange(256) + 0.5) * 0.25 - 32, (np.arange(256) + 0.5) * 0.25 - 32, indexing='ij')
    r2 = x * x + y * y
    valid15 = (r2 >= 9.0) & (r2 <= 225.0)
    return valid15.ravel()


NEAR15 = make_near15m_mask()


def score_std_and_near15(s, ch):
    """Return (3-30m ring IoU, representation-independent 3-15m near-field ring IoU)."""
    q = s['b'].copy()
    for k, o in s['o'].items():
        lvl = ch.get(k, 0)
        q[o['m'][lvl]] = True
    g = s['g']
    std_iou = float((q & g).sum() / max(1, (q | g).sum()))
    q15 = q[NEAR15]
    g15 = g[NEAR15]
    near15_iou = float((q15 & g15).sum() / max(1, (q15 | g15).sum())) if (q15 | g15).any() else None
    return std_iou, near15_iou


def build_noma_candidates_fair(g, H, err, rng_seed, res, alpha_grid=(0.55, 0.65, 0.75, 0.85, 0.90, 0.95)):
    """Fair 2-user paired power-domain NOMA candidates:
    - Always includes 1-user MRT fallback for EVERY car i in range(n).
    - For every pair (i, j) and decoding order (weak=w, strong=s), picks best shared beam
      among {MRT_w, MRT_s, sum_MRT, dom_eig} and RETAINS ALL alpha power splits for
      semantic-aware utility selection (matching RSMA's freedom).
    """
    n = len(g)
    h, var, S = ar.posterior(g, H, err, np.random.default_rng(rng_seed))
    meta = []

    # 1-user MRT fallback for every car (even when n >= 2)
    for u in range(n):
        wu = h[u].conj() / max(np.linalg.norm(h[u]), 1e-20) * np.sqrt(phy.PT)
        gain = abs(S[:, u] @ wu) ** 2
        r = 144.0 * np.log2(1.0 + gain / ar.N)
        c = float(np.quantile(r, 0.1, method='lower'))
        cap = np.zeros((n, 2))
        cap[u, 1] = c
        meta.append({
            'mode': 'N', 'ids': [u], 'weak': u, 'strong': u,
            'alpha': 0.0, 'cap': cap, 'w': wu, 'single': True,
        })

    if n < 2:
        return meta

    alphas = np.array(alpha_grid, dtype=float)
    pw = alphas[:, None]
    ps = (1.0 - alphas)[:, None]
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
                # Pick best beam per (pair, order) using sum-goodput, then KEEP all alphas
                best_beam = None
                best_score = -1.0
                for bm in beams:
                    g_w = abs(S[:, w_idx] @ bm) ** 2 * phy.PT
                    g_s = abs(S[:, s_idx] @ bm) ** 2 * phy.PT
                    r_ww = 144.0 * np.log2(1.0 + pw * g_w[None] / (ar.N + ps * g_w[None]))
                    r_ws = 144.0 * np.log2(1.0 + pw * g_s[None] / (ar.N + ps * g_s[None]))
                    r_s = 144.0 * np.log2(1.0 + ps * g_s[None] / (ar.N + res * pw * g_s[None]))
                    cw = np.quantile(np.minimum(r_ww, r_ws), 0.1, axis=1, method='lower')
                    cs = np.quantile(r_s, 0.1, axis=1, method='lower')
                    ok = (r_ww >= cw[:, None]) & (r_ws >= cw[:, None])
                    good = (cw[:, None] * ok + cs[:, None] * ok * (r_s >= cs[:, None])).mean(axis=1)
                    sc_max = float(good.max())
                    if sc_max > best_score:
                        best_score = sc_max
                        best_beam = (bm, cw, cs)
                bm_b, cw_arr, cs_arr = best_beam
                for a_idx, alpha in enumerate(alphas):
                    cap = np.zeros((n, 2))
                    cap[w_idx, 0] = float(cw_arr[a_idx])
                    cap[s_idx, 0] = float(cw_arr[a_idx])
                    cap[s_idx, 1] = float(cs_arr[a_idx])
                    meta.append({
                        'mode': 'N', 'ids': [w_idx, s_idx], 'weak': w_idx, 'strong': s_idx,
                        'alpha': float(alpha), 'cap': cap, 'w': bm_b * np.sqrt(phy.PT), 'single': False,
                    })
    return meta


def noma_actual_rates(G, nc, res):
    if nc['single']:
        u = nc['strong']
        g0 = abs(G[u] @ nc['w']) ** 2
        return {'r_ww': 0.0, 'r_ws': 0.0, 'r_s': float(144.0 * np.log2(1.0 + g0 / ar.N))}
    w_idx, s_idx = nc['weak'], nc['strong']
    a = nc['alpha']
    gw = abs(G[w_idx] @ nc['w']) ** 2
    gs = abs(G[s_idx] @ nc['w']) ** 2
    return {
        'r_ww': float(144.0 * np.log2(1.0 + a * gw / (ar.N + (1.0 - a) * gw))),
        'r_ws': float(144.0 * np.log2(1.0 + a * gs / (ar.N + (1.0 - a) * gs))),
        'r_s': float(144.0 * np.log2(1.0 + (1.0 - a) * gs / (ar.N + res * a * gs))),
    }


from .driving_objective import marginal

def build_orders_v2(group, done, parts, levels, sem_mode):
    """sem_mode in {'nofb_rel', 'nofb_norel', 'fb_rel', 'fb_norel', 'dist', 'full', 'box', 'hull'}."""
    public = collections.defaultdict(list)
    private = [[] for _ in group]
    dist_lvl = {0: 0.0, 1: 0.5, 2: 1.0, 4: 1.0}
    for i, s in enumerate(group):
        for k, o in s['o'].items():
            old = done[i].get(k, 0)
            for j in levels:
                if j <= old:
                    continue
                if sem_mode == 'dist':
                    # Marginal distance reward — NO double counting between box and hull upgrade
                    gain = float((dist_lvl[j] - dist_lvl[old]) / (float(o['f'][4]) + 1.0))
                elif sem_mode == 'nofb_norel':
                    gain = float(o['base'][j] - o['base'][old])
                elif sem_mode == 'fb_norel':
                    gain = float(o['feedback'][j] - o['feedback'][old])
                elif sem_mode in ('nofb_rel', 'full', 'box', 'hull'):
                    gain = marginal(o['base'], old, j, o['rel'])
                else:  # 'fb_rel'
                    gain = float((o['feedback'][j] - o['feedback'][old]) * o['rel'])
                if gain <= 0:
                    continue
                left = int(o['c'][j]) - parts[i].get((k, j), 0)
                if left <= 0:
                    continue
                key = (k, j, left)
                public[key].append((i, gain))
                private[i].append((key, [(i, gain)]))

    def rank(item):
        return -sum(g_v for _, g_v in item[1]) / (item[0][2] + HEADER)

    return [sorted(public.items(), key=rank)] + [sorted(p, key=rank) for p in private]


def select_rsma_action(group, state, cands, pol, levels, sem_mode):
    done, parts = state
    orders = build_orders_v2(group, done, parts, levels, sem_mode)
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
    done, parts = state
    orders = build_orders_v2(group, done, parts, levels, sem_mode)
    best = None
    for idx, nc in enumerate(noma_cands):
        if nc['single']:
            u = nc['strong']
            if not orders[u + 1]:
                continue
            cap_bits = nc['cap'][u, 1]
            room = start = int(cap_bits) // 8 * 8
            items = []
            selected = set()
            gain = progress = 0.0
            for (k, j, left), users in orders[u + 1]:
                if room <= HEADER:
                    break
                if k in selected:
                    continue
                selected.add(k)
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


def step_rsma_ledger(state, packets, actual_r, ledger, slot):
    """Exact 3-tier delivery accounting:
      - sent_c / sent_p: air-interface bytes*8 (incl. packet headers)
      - rx_c   / rx_p  : payload bits decoded at intended recipient(s)
      - eff_c  / eff_p : payload bits belonging to COMPLETED records at intended recipient(s)
      - cross_same / cross_diff: completed records combining C+P in same slot vs across slots
    """
    done = [d.copy() for d in state[0]]
    parts = [p.copy() for p in state[1]]
    led = {k: list(v) for k, v in ledger.items()}
    sent_c = sent_p = rx_c = rx_p = eff_c = eff_p = 0
    out_c = out_p = 0
    cross_same = cross_diff = box_done = hull_done = 0

    c_size = packets[0][0]
    for size, items, is_c in packets:
        if size <= 0 or not items:
            continue
        if is_c:
            sent_c += size
            u_set = sorted({it[0] for it in items})
            if any(c_size > actual_r[u, 0] for u in u_set):
                out_c += 1
        else:
            sent_p += size
            u0 = items[0][0]
            if c_size > actual_r[u0, 0] or size > actual_r[u0, 1]:
                out_p += 1

        for u, k, j, take, left in items:
            if c_size > actual_r[u, 0] or (not is_c and size > actual_r[u, 1]):
                continue
            if is_c:
                rx_c += take
            else:
                rx_p += take
            lkey = (u, k, j)
            led.setdefault(lkey, []).append(('c' if is_c else 'p', take, slot))
            if take == left:
                segs = led.pop(lkey)
                streams = {s_t for s_t, _, _ in segs}
                for s_t, b_t, _ in segs:
                    if s_t == 'c':
                        eff_c += b_t
                    else:
                        eff_p += b_t
                if len(streams) > 1:
                    slots_used = {sl for _, _, sl in segs}
                    if len(slots_used) == 1:
                        cross_same += 1
                    else:
                        cross_diff += 1
                done[u][k] = j
                if j == 1:
                    box_done += 1
                elif j in (2, 4):
                    hull_done += 1
            else:
                parts[u][k, j] = parts[u].get((k, j), 0) + take

    return (done, parts), led, dict(
        sent_c=sent_c, sent_p=sent_p, rx_c=rx_c, rx_p=rx_p,
        eff_c=eff_c, eff_p=eff_p, out_c=out_c, out_p=out_p,
        cross_same=cross_same, cross_diff=cross_diff,
        box_done=box_done, hull_done=hull_done,
    )


def step_noma_ledger(state, packets, nc, act_r, ledger, slot):
    done = [d.copy() for d in state[0]]
    parts = [p.copy() for p in state[1]]
    led = {k: list(v) for k, v in ledger.items()}
    sent_p = rx_p = eff_p = out_p = box_done = hull_done = 0

    def apply_pkt(size, items, ok):
        nonlocal sent_p, rx_p, eff_p, out_p, box_done, hull_done
        sent_p += size
        if not ok:
            out_p += 1
            return
        for u, k, j, take, left in items:
            rx_p += take
            lkey = (u, k, j)
            led.setdefault(lkey, []).append(('p', take, slot))
            if take == left:
                segs = led.pop(lkey)
                eff_p += sum(b_t for _, b_t, _ in segs)
                done[u][k] = j
                box_done += int(j == 1)
                hull_done += int(j in (2, 4))
            else:
                parts[u][k, j] = parts[u].get((k, j), 0) + take

    if nc['single']:
        size, items, _ = packets[1]
        apply_pkt(size, items, size <= act_r['r_s'])
    else:
        w_size, w_items, _ = packets[0]
        s_size, s_items, _ = packets[1]
        w_ok = w_size <= act_r['r_ww']
        s_ok = (w_size <= act_r['r_ws']) and (s_size <= act_r['r_s'])
        apply_pkt(w_size, w_items, w_ok)
        apply_pkt(s_size, s_items, s_ok)

    return (done, parts), led, dict(
        sent_c=0, sent_p=sent_p, rx_c=0, rx_p=rx_p,
        eff_c=0, eff_p=eff_p, out_c=0, out_p=out_p,
        cross_same=0, cross_diff=0, box_done=box_done, hull_done=hull_done,
    )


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
    # All non-FB semantic variants use No-Feedback (main system candidate)
    sem_specs = [
        ('Full-2D-zlib', (4,), 'full'),
        ('Box-Only',     (1,), 'box'),
        ('Hull-Only',    (2,), 'hull'),
        ('Dist-Only',    (1, 2), 'dist'),
        ('NoFB-NoRel',   (1, 2), 'nofb_norel'),
        ('NoFB-Rel',     (1, 2), 'nofb_rel'),
        ('FB-NoRel',     (1, 2), 'fb_norel'),
        ('FB-Rel',       (1, 2), 'fb_rel'),
    ]
    all_keys = [('MA', t) for t, _ in ma_specs] + [('SEM', t) for t, _, _ in sem_specs]
    states = {k: ([{} for _ in g], [{} for _ in g]) for k in all_keys}
    ledgers = {k: {} for k in all_keys}
    slot_std = {k: [] for k in all_keys}
    slot_n15 = {k: [] for k in all_keys}
    stats = {k: dict(sent_c=0, sent_p=0, rx_c=0, rx_p=0, eff_c=0, eff_p=0,
                     out_c=0, out_p=0, cross_same=0, cross_diff=0,
                     box_done=0, hull_done=0) for k in all_keys}
    alpha_grid = [0.5, 0.75, 0.85, 0.90, 0.95, 0.97, 0.985, 0.99]

    with patch.object(phy, 'PT', pt), patch.object(ar, 'N', 180000 * 10**(-19.5)):
        _, _, slot_draws = make_block_fading_slots(g, sc, fr, mix, fc, err, n_slots=5)
        for slot in range(5):
            H, G, post = slot_draws[slot]
            rng_seed = [73, sc, fr] if not slot else [73, sc, fr, slot]
            with patch.object(ar, 'posterior', post):
                p_ref, _, cap_ref, W_ref = ar.plan(g, H, err, rng_seed, refine=True, residual=res)
                p_ext, cap_ext, W_ext = build_extra_mixed_candidates(g, H, err, rng_seed, res, alpha_grid)
                noma_cands = build_noma_candidates_fair(g, H, err, rng_seed, res)

                p = np.vstack([p_ref, p_ext])
                cap = np.vstack([cap_ref, cap_ext])
                W = np.vstack([W_ref, W_ext])
                actual = ar.rates(G[None], W, res)[0]
                cands = []
                for i, powr in enumerate(p):
                    ids = np.flatnonzero(powr[1:] > 0).tolist()
                    mode = 'C' if not ids else ('P' if powr[0] == 0 else 'M')
                    cands.append((mode, ids, cap[i], i))

                # Part A: MA baselines under NoFB-Rel (main candidate without extra point-count feedback)
                for tag, pol in ma_specs:
                    key = ('MA', tag)
                    if pol == 'N':
                        act = select_noma_action(g, states[key], noma_cands, (1, 2), 'nofb_rel')
                        if act:
                            _, pkts, idx = act
                            nc = noma_cands[idx]
                            act_r = noma_actual_rates(G, nc, res)
                            states[key], ledgers[key], st = step_noma_ledger(states[key], pkts, nc, act_r, ledgers[key], slot)
                            for sk, sv in st.items():
                                stats[key][sk] += sv
                    else:
                        act = select_rsma_action(g, states[key], cands, pol, (1, 2), 'nofb_rel')
                        if act:
                            _, pkts, idx, _ = act
                            states[key], ledgers[key], st = step_rsma_ledger(states[key], pkts, actual[idx], ledgers[key], slot)
                            for sk, sv in st.items():
                                stats[key][sk] += sv
                    pairs = [score_std_and_near15(s, d) for s, d in zip(g, states[key][0])]
                    slot_std[key].append([x[0] for x in pairs])
                    nvals = [x[1] for x in pairs if x[1] is not None]
                    slot_n15[key].append(float(np.mean(nvals)) if nvals else None)

                # Part B: Semantic ablations under frozen RSMA
                for tag, levels, sem_mode in sem_specs:
                    key = ('SEM', tag)
                    act = select_rsma_action(g, states[key], cands, 'CPM', levels, sem_mode)
                    if act:
                        _, pkts, idx, _ = act
                        states[key], ledgers[key], st = step_rsma_ledger(states[key], pkts, actual[idx], ledgers[key], slot)
                        for sk, sv in st.items():
                            stats[key][sk] += sv
                    pairs = [score_std_and_near15(s, d) for s, d in zip(g, states[key][0])]
                    slot_std[key].append([x[0] for x in pairs])
                    nvals = [x[1] for x in pairs if x[1] is not None]
                    slot_n15[key].append(float(np.mean(nvals)) if nvals else None)

    fb_bits_per_car = float(np.mean([20 * len(s['o']) for s in g]))
    out = {'sc': sc, 'fr': fr, 'fb_bits_per_car': fb_bits_per_car, 'MA': {}, 'SEM': {}}
    for grp, tag in all_keys:
        arr = np.array(slot_std[(grp, tag)])
        nv = [x for x in slot_n15[(grp, tag)] if x is not None]
        out[grp][tag] = dict(
            slot_mean=arr.mean(axis=1).tolist(),
            overall=float(arr.mean()),
            near15_mean=float(np.mean(nv)) if nv else None,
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
    lines.append(f"Stage 3 Step 1 (fixed v2) — microMix, 40 dB SIC, {len(records)} snaps / {len(sc_list)} train scenes")

    lines.append("\n=== Part A: Multiple-Access Baselines (Graded, NoFB-Rel, fair 2U-NOMA) ===")
    lines.append(f"{'policy':9s} | {'meanIoU':8s} | {'P10':5s} | {'sentC/P':10s} | {'rxC/P':10s} | {'effC/P':10s} | {'effC%':6s} | {'sm/df':7s} | {'outC/P':7s}")
    ma_tags = ['OMA-TDMA', 'SDMA', 'NOMA-2U', 'Common', 'Switch', 'RSMA']
    ma_sc = {}
    for tag in ma_tags:
        smat = np.array([r['MA'][tag]['slot_mean'] for r in records]) * 100
        car_all = np.concatenate([np.array(r['MA'][tag]['car_mean']) for r in records]) * 100
        def avg(k): return float(np.mean([r['MA'][tag]['stats'][k] for r in records]))
        eff_c, eff_p = avg('eff_c'), avg('eff_p')
        eff_pct = 100.0 * eff_c / max(1.0, eff_c + eff_p)
        cs = sum(r['MA'][tag]['stats']['cross_same'] for r in records)
        cd = sum(r['MA'][tag]['stats']['cross_diff'] for r in records)
        oc = sum(r['MA'][tag]['stats']['out_c'] for r in records)
        op = sum(r['MA'][tag]['stats']['out_p'] for r in records)
        lines.append(
            f"{tag:9s} | {smat.mean():7.3f}% | {np.percentile(car_all,10):5.2f} | "
            f"{avg('sent_c'):4.0f}/{avg('sent_p'):<5.0f} | "
            f"{avg('rx_c'):4.0f}/{avg('rx_p'):<5.0f} | "
            f"{eff_c:4.0f}/{eff_p:<5.0f} | {eff_pct:5.1f}% | {cs:3d}/{cd:<3d} | {oc:3d}/{op:<3d}"
        )
        ma_sc[tag] = [np.mean([r['MA'][tag]['overall'] * 100 for r in records if r['sc'] == sc]) for sc in sc_list]

    lines.append("\n  Paired diffs vs RSMA (scene-level 95% CI):")
    for ref in ['OMA-TDMA', 'SDMA', 'NOMA-2U', 'Common', 'Switch']:
        m, lo, hi, w, tot = paired_ci(ma_sc['RSMA'], ma_sc[ref])
        lines.append(f"    RSMA - {ref:8s}: {m:+.3f} pp  95% CI [{lo:+.3f}, {hi:+.3f}]  (win={w}/{tot})")
    lines.append("  (Notes: rxC/P=payload bits decoded by intended recipient; effC/P=payload bits of COMPLETED records; sm/df=same-slot/cross-slot C+P completions)")

    lines.append("\n=== Part B: Semantic Ablations under RSMA (near15mIoU = representation-independent 3-15m ring) ===")
    lines.append(f"{'variant':12s} | {'meanIoU':8s} | {'near15m':8s} | {'s1':5s} {'s5':5s} | {'sent/sn':7s} | {'eff/sn':7s} | {'box/hull':9s} | {'fb/car':6s}")
    sem_tags = ['Full-2D-zlib', 'Box-Only', 'Hull-Only', 'Dist-Only', 'NoFB-NoRel', 'NoFB-Rel', 'FB-NoRel', 'FB-Rel']
    sem_sc, sem_n15_sc = {}, {}
    fb_avg = float(np.mean([r['fb_bits_per_car'] for r in records]))
    for tag in sem_tags:
        smat = np.array([r['SEM'][tag]['slot_mean'] for r in records]) * 100
        nvals = [r['SEM'][tag]['near15_mean'] * 100 for r in records if r['SEM'][tag]['near15_mean'] is not None]
        n15_s = f"{np.mean(nvals):7.3f}%" if nvals else "    N/A "
        sent = np.mean([r['SEM'][tag]['stats']['sent_c'] + r['SEM'][tag]['stats']['sent_p'] for r in records])
        eff = np.mean([r['SEM'][tag]['stats']['eff_c'] + r['SEM'][tag]['stats']['eff_p'] for r in records])
        bd = sum(r['SEM'][tag]['stats']['box_done'] for r in records)
        hd = sum(r['SEM'][tag]['stats']['hull_done'] for r in records)
        fb = fb_avg if tag.startswith('FB-') else 0.0
        lines.append(
            f"{tag:12s} | {smat.mean():7.3f}% | {n15_s} | {smat[:,0].mean():5.2f} {smat[:,4].mean():5.2f} | "
            f"{sent:7.0f} | {eff:7.0f} | {bd:4d}/{hd:<4d} | {fb:5.0f}b"
        )
        sem_sc[tag] = [np.mean([r['SEM'][tag]['overall'] * 100 for r in records if r['sc'] == sc]) for sc in sc_list]
        sem_n15_sc[tag] = [np.mean([r['SEM'][tag]['near15_mean'] * 100 for r in records if r['sc'] == sc and r['SEM'][tag]['near15_mean'] is not None]) for sc in sc_list]

    lines.append("\n  Paired diffs vs NoFB-Rel (scene-level 95% CI, meanIoU / near15mIoU):")
    for ref in ['Full-2D-zlib', 'Box-Only', 'Hull-Only', 'Dist-Only', 'NoFB-NoRel', 'FB-Rel']:
        m, lo, hi, w, tot = paired_ci(sem_sc['NoFB-Rel'], sem_sc[ref])
        m15, lo15, hi15, w15, _ = paired_ci(sem_n15_sc['NoFB-Rel'], sem_n15_sc[ref])
        lines.append(f"    NoFB-Rel - {ref:12s}: IoU {m:+.3f} [{lo:+.3f},{hi:+.3f}] ({w}/{tot}) | near15m {m15:+.3f} [{lo15:+.3f},{hi15:+.3f}] ({w15}/{tot})")

    m_fb, lo_fb, hi_fb, w_fb, tot = paired_ci(sem_sc['NoFB-NoRel'], sem_sc['FB-NoRel'])
    m_fb15, lo_fb15, hi_fb15, w_fb15, _ = paired_ci(sem_n15_sc['NoFB-NoRel'], sem_n15_sc['FB-NoRel'])
    lines.append(f"    NoFB-NoRel - FB-NoRel  : IoU {m_fb:+.3f} [{lo_fb:+.3f},{hi_fb:+.3f}] ({w_fb}/{tot}) | near15m {m_fb15:+.3f} [{lo_fb15:+.3f},{hi_fb15:+.3f}] ({w_fb15}/{tot})")
    return "\n".join(lines)


def main():
    t0 = time.perf_counter()
    print("Loading 24 train audit scenes with evaluate.py zlib full-point codec ...", flush=True)
    groups = load_demand_with_full_codec()
    sc_use = sorted({g[0]['sc'] for g in groups})
    print(f"Loaded {len(groups)} eval snapshots / {len(sc_use)} scenes ({time.perf_counter()-t0:.1f}s)", flush=True)
    pt, fc, mix, err, res = 10**(-0.6) * 0.009, 4.0, True, 0.02, 1e-4
    records = []
    for i, g in enumerate(groups, 1):
        records.append(run_snapshot(g, pt, fc, mix, err, res))
        if i % 15 == 0 or i == len(groups):
            print(f"  progress {i}/{len(groups)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    txt = format_report(records, sc_use)
    print("\n" + txt, flush=True)
    (ar.OUT / 'stage3_step1_fixed_summary.txt').write_text(txt, encoding='utf-8')
    (ar.OUT / 'stage3_step1_fixed_results.json').write_text(json.dumps(records), encoding='utf-8')
    print(f"\nSaved to {ar.OUT / 'stage3_step1_fixed_summary.txt'} and stage3_step1_fixed_results.json", flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
