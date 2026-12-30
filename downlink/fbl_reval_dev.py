"""P0 & P1 dev-only Finite-Blocklength (FBL) re-evaluation on probe/urllc-headroom.

Scope:
  - 21 dev scenes, frame 50 (5 slots each = 105 slots for MA policies; 6 seeds = 630 slots for pair_v2_K5r)
  - ZERO modifications to frozen modules, weights, driving_objective, or holdout37 scenes
  - ZERO retraining

Three regimes compared:
  1. shannon_shannon : original Shannon cap planning + Shannon decode
  2. shannon_fbl     : original Shannon cap planning + FBL decode check (shows naive gap)
  3. fbl_fbl         : FBL cap enforced BEFORE rate selection & packing + FBL decode check

Also runs P1 power-split sweep (alpha = p_c / P_max in [0, 1]) on slot 0 of all 21 dev scenes
to test whether FBL shifts the optimal common/private power region or shrinks/expands mixed-mode viability.

Run: python -B -m downlink.fbl_reval_dev
"""
from pathlib import Path
from statistics import NormalDist
import json
import numpy as np
import torch

from .dev6 import a, dev, single, network, paths
from .qos_lexico_dev import eval_common_cand, eval_pm_cand, obs_fn, power, utility, reference, learned_topk

OUT = a.OUT / 'fbl_reval_dev'
N_USES = 144
EPS_TOTAL = 1e-5
_Z_CACHE = {}


def z_val(n_events, eps=EPS_TOTAL):
    if n_events not in _Z_CACHE:
        _Z_CACHE[n_events] = NormalDist().inv_cdf(1.0 - eps / n_events)
    return _Z_CACHE[n_events]


def fbl_transform(rates, n_events, n_uses=N_USES, eps=EPS_TOTAL):
    """Polyanskiy 2nd-order normal approximation (bits/slot) for complex AWGN."""
    if n_events <= 0:
        return rates
    z = z_val(n_events, eps)
    disp = np.maximum(0.0, 1.0 - np.power(2.0, -2.0 * rates / n_uses))
    return np.maximum(0.0, rates - z * np.sqrt(n_uses * disp) / np.log(2.0))


def cand_n_events(mode, ids, n_users):
    """Conservative pre-packing decoding-event budget per candidate."""
    if mode == 'C':
        return n_users
    if mode == 'P':
        return len(ids)
    # Mixed: all users may decode common, len(ids) users decode private
    return n_users + len(ids)


def fbl_cap_cands(cands, n_users):
    out = []
    for mode, ids, cap, idx in cands:
        n_ev = cand_n_events(mode, ids, n_users)
        out.append((mode, ids, fbl_transform(cap, n_ev), idx))
    return out


def apply_with_mode(state, ledger, act, pol, w, G, t, rx_mode):
    if act is None:
        return state, ledger, {}, (0, 0, 0, 0)
    packets = act[1]
    actual = a.ar.rates(G[None], w[None], a.RES)[0, 0]
    if rx_mode == 'fbl':
        c_size = packets[0][0]
        private = {items[0][0]: size for size, items, is_c in packets if not is_c and size}
        users = {it[0] for size, items, is_c in packets for it in items}
        n_ev = len(private) + len(users) * int(c_size > 0)
        eff_rates = fbl_transform(actual, n_ev)
    else:
        eff_rates = actual

    # Count per-receiver packet checks (matching link_probe2 convention)
    c_size = packets[0][0]
    private = {items[0][0]: size for size, items, is_c in packets if not is_c and size}
    users = {it[0] for size, items, is_c in packets for it in items}
    c_ok = c_tot = p_ok = p_tot = 0
    for u in sorted(users):
        if c_size > 0:
            c_tot += 1
            if c_size <= eff_rates[u, 0]:
                c_ok += 1
        pb = private.get(u, 0)
        if pb > 0:
            p_tot += 1
            if c_size <= eff_rates[u, 0] and pb <= eff_rates[u, 1]:
                p_ok += 1

    st_new, led_new, info = a.ref.step_rsma_ledger(state, packets, eff_rates, ledger, t)
    return st_new, led_new, info, (c_ok, c_tot, p_ok, p_tot)


def run_ma_episode(g, slots, pol, plan_mode, rx_mode):
    """Run 5-slot episode for Common ('C'), SDMA ('P'), Switch ('CP'), or RSMA ('CPM')."""
    st = a.empty(g)
    led = {}
    n_users = len(g)
    sent_c = sent_p = eff_c = eff_p = out_c = out_p = 0
    dual_tx = dual_rx = active_slots = 0
    c_ok = c_tot = p_ok = p_tot = 0
    for t, (H, G, post) in enumerate(slots):
        active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        act = w = None
        if active:
            active_slots += 1
            cs, ws = a.fast(g, H, post, t, pol, legacy8=False)
            if plan_mode == 'fbl':
                cs = fbl_cap_cands(cs, n_users)
            act = a.select(g, st, pol, cs)
            if act:
                w = ws[act[2]].copy()
        st, led, r, chk = apply_with_mode(st, led, act, pol, w, G, t, rx_mode)
        sc_b = r.get('sent_c', 0)
        sp_b = r.get('sent_p', 0)
        sent_c += sc_b
        sent_p += sp_b
        eff_c += r.get('eff_c', 0)
        eff_p += r.get('eff_p', 0)
        out_c += r.get('out_c', 0)
        out_p += r.get('out_p', 0)
        if sc_b > 0 and sp_b > 0:
            dual_tx += 1
        if r.get('rx_c', 0) > 0 and r.get('rx_p', 0) > 0:
            dual_rx += 1
        c_ok += chk[0]; c_tot += chk[1]; p_ok += chk[2]; p_tot += chk[3]
    tab = reference(g)
    scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
    near_vals = [v for _, v in scores if v is not None]
    return dict(
        sc=g[0]['sc'],
        u100=float(100.0 * utility(tab, st[0])),
        giou=float(100.0 * np.mean([u for u, _ in scores])),
        niou=float(100.0 * np.mean(near_vals)) if near_vals else float('nan'),
        sent_c=sent_c, sent_p=sent_p,
        eff_c=eff_c, eff_p=eff_p,
        out_c=out_c, out_p=out_p,
        dual_tx=dual_tx, dual_rx=dual_rx, active=active_slots,
        c_ok=c_ok, c_tot=c_tot, p_ok=p_ok, p_tot=p_tot,
    )


@torch.inference_mode()
def run_solver_episode(g, slots, model, net, plan_mode, rx_mode, K=5):
    """Run frozen pair_v2_K5r (no refine, or with FBL-consistent cap before selection)."""
    st = a.empty(g)
    led = {}
    n_users = len(g)
    sent_c = sent_p = eff_c = eff_p = out_c = out_p = 0
    dual_tx = dual_rx = active_slots = 0
    c_ok = c_tot = p_ok = p_tot = 0
    a.encode(model, g)
    for t, (H, G, post) in enumerate(slots):
        active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        act = w = None
        if active:
            active_slots += 1
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            c, w0 = eval_common_cand(h, var, S)
            cs = [c]
            ws = [w0]
            x = obs_fn(g, st, H, t)
            props = (
                [(*power(j, z, n_users), 'M' if j > 31 else 'P') for j, z in learned_topk(net, x[None], K)]
                if x is not None else []
            )
            if props:
                beams = a.ar.beams(h, var, np.stack([r[0] for r in props]), True)
                caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
                for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
                    cs.append((m, ids, cap, len(ws)))
                    ws.append(wi)
            if plan_mode == 'fbl':
                cs = fbl_cap_cands(cs, n_users)
            act = a.select(g, st, 'CPM', cs)
            if act:
                w = ws[act[2]].copy()
        st, led, r, chk = apply_with_mode(st, led, act, 'CPM', w, G, t, rx_mode)
        sc_b = r.get('sent_c', 0)
        sp_b = r.get('sent_p', 0)
        sent_c += sc_b
        sent_p += sp_b
        eff_c += r.get('eff_c', 0)
        eff_p += r.get('eff_p', 0)
        out_c += r.get('out_c', 0)
        out_p += r.get('out_p', 0)
        if sc_b > 0 and sp_b > 0:
            dual_tx += 1
        if r.get('rx_c', 0) > 0 and r.get('rx_p', 0) > 0:
            dual_rx += 1
        c_ok += chk[0]; c_tot += chk[1]; p_ok += chk[2]; p_tot += chk[3]
    tab = reference(g)
    scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
    near_vals = [v for _, v in scores if v is not None]
    return dict(
        sc=g[0]['sc'],
        u100=float(100.0 * utility(tab, st[0])),
        giou=float(100.0 * np.mean([u for u, _ in scores])),
        niou=float(100.0 * np.mean(near_vals)) if near_vals else float('nan'),
        sent_c=sent_c, sent_p=sent_p,
        eff_c=eff_c, eff_p=eff_p,
        out_c=out_c, out_p=out_p,
        dual_tx=dual_tx, dual_rx=dual_rx, active=active_slots,
        c_ok=c_ok, c_tot=c_tot, p_ok=p_ok, p_tot=p_tot,
    )


def power_sweep_slot0(g, slot):
    """P1: Sweep alpha = p_c / P_max in {0.0, 0.05, ..., 1.0} for the best private subset at slot 0."""
    H, G, post = slot
    st = a.empty(g)
    n_users = len(g)
    h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, 0)))
    # Identify the best non-Common user subset from original RSMA search at slot 0
    cs_orig, _ = a.fast(g, H, post, 0, 'CPM', legacy8=False)
    pm_cands = [c for c in cs_orig if c[0] in ('P', 'M') and c[1]]
    if not pm_cands:
        return None
    best_pm = a.select(g, st, 'CPM', pm_cands)
    if best_pm is None:
        return None
    ids = cs_orig[best_pm[2]][1]
    tab = reference(g)
    alphas = np.linspace(0.0, 1.0, 21)

    res = {}
    for mode in ('shannon', 'fbl'):
        curve = []
        for alpha in alphas:
            if alpha >= 1.0 - 1e-12:
                c, w = eval_common_cand(h, var, S)
                m = 'C'
                cur_ids = []
            else:
                p = np.zeros(n_users + 1, dtype=float)
                p[0] = alpha
                share = (1.0 - alpha) / len(ids)
                for u in ids:
                    p[u + 1] = share
                m = 'P' if alpha <= 1e-12 else 'M'
                cur_ids = ids
                c, w = eval_pm_cand(h, var, S, p, cur_ids, m)
            if mode == 'fbl':
                c = (c[0], c[1], fbl_transform(c[2], cand_n_events(m, cur_ids, n_users)), c[3])
            act = a.select(g, st, 'CPM', [c])
            if act is None:
                u_val = 0.0
                ok_rx = False
            else:
                after, _, r, _ = apply_with_mode(st, {}, act, 'CPM', w, G, 0, mode)
                u_val = float(100.0 * utility(tab, after[0]))
                ok_rx = (r.get('out_c', 0) == 0 and r.get('out_p', 0) == 0)
            curve.append((float(alpha), u_val, ok_rx))
        u_arr = np.array([x[1] for x in curve])
        best_idx = int(np.argmax(u_arr))
        u_pure_p = u_arr[0]
        u_pure_c = u_arr[-1]
        best_mixed_idx = int(np.argmax(u_arr[1:-1])) + 1
        u_best_mixed = u_arr[best_mixed_idx]
        res[mode] = dict(
            alpha_star=float(alphas[best_idx]),
            u_star=float(u_arr[best_idx]),
            u_pure_c=float(u_pure_c),
            u_pure_p=float(u_pure_p),
            u_best_mixed=float(u_best_mixed),
            alpha_mixed=float(alphas[best_mixed_idx]),
            mixed_beats_both=bool(u_best_mixed > max(u_pure_c, u_pure_p) + 1e-9),
            curve=curve,
        )
    return dict(sc=g[0]['sc'], n_users=n_users, ids=list(ids), shannon=res['shannon'], fbl=res['fbl'])


def summarize_rows(rows):
    u = np.mean([r['u100'] for r in rows])
    g = np.mean([r['giou'] for r in rows])
    n = np.mean([r['niou'] for r in rows if not np.isnan(r['niou'])])
    sc_b = sum(r['sent_c'] for r in rows)
    sp_b = sum(r['sent_p'] for r in rows)
    ec_b = sum(r['eff_c'] for r in rows)
    ep_b = sum(r['eff_p'] for r in rows)
    oc = sum(r['out_c'] for r in rows)
    op = sum(r['out_p'] for r in rows)
    dtx = sum(r['dual_tx'] for r in rows)
    drx = sum(r['dual_rx'] for r in rows)
    act = sum(r['active'] for r in rows)
    c_ok = sum(r['c_ok'] for r in rows)
    c_tot = sum(r['c_tot'] for r in rows)
    p_ok = sum(r['p_ok'] for r in rows)
    p_tot = sum(r['p_tot'] for r in rows)
    return dict(
        n=len(rows), u100=u, giou=g, niou=n,
        sent_c=sc_b, sent_p=sp_b,
        eff_c=ec_b, eff_p=ep_b,
        priv_eff_pct=(100.0 * ep_b / (ec_b + ep_b)) if (ec_b + ep_b) else 0.0,
        out_c=oc, out_p=op,
        dual_tx=dtx, dual_rx=drx, active=act,
        dual_tx_pct=(100.0 * dtx / act) if act else 0.0,
        c_ok=c_ok, c_tot=c_tot, c_pass=(100.0 * c_ok / c_tot) if c_tot else 0.0,
        p_ok=p_ok, p_tot=p_tot, p_pass=(100.0 * p_ok / p_tot) if p_tot else 0.0,
    )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    model, gs = dev()
    dev_f50 = [g for g in gs if g[0]['fr'] == 50]
    assert len(dev_f50) == 21
    print(f'Loaded {len(dev_f50)} dev frame-50 snapshots.', flush=True)

    regimes = [
        ('shannon_shannon', 'shannon', 'shannon'),
        ('shannon_fbl', 'shannon', 'fbl'),
        ('fbl_fbl', 'fbl', 'fbl'),
    ]
    policies = [
        ('Common', 'C'),
        ('SDMA', 'P'),
        ('Switch', 'CP'),
        ('RSMA', 'CPM'),
    ]

    ma_summary = {}
    for reg_name, plan_m, rx_m in regimes:
        ma_summary[reg_name] = {}
        print(f'\n=== MA Regime: {reg_name} ===', flush=True)
        for pol_name, pol_code in policies:
            rows = []
            for g in dev_f50:
                slots = a.slots(g)
                a.encode(model, g)
                rows.append(run_ma_episode(g, slots, pol_code, plan_m, rx_m))
            s = summarize_rows(rows)
            ma_summary[reg_name][pol_name] = s
            print(
                f"{pol_name:6s} | U={s['u100']:.4f} | gIoU={s['giou']:.3f}% nIoU={s['niou']:.3f}% "
                f"| dualTX={s['dual_tx']}/{s['active']} ({s['dual_tx_pct']:.1f}%) "
                f"| pEff={s['priv_eff_pct']:.1f}% | out={s['out_c']}/{s['out_p']} "
                f"| C_ok={s['c_ok']}/{s['c_tot']} ({s['c_pass']:.1f}%) "
                f"| P_ok={s['p_ok']}/{s['p_tot']} ({s['p_pass']:.1f}%)",
                flush=True,
            )

    # Also check pair_v2_K5r (6 seeds, no refine, exact FBL cap vs Shannon cap)
    jobs = [(i, network(p)) for k, i, p in paths() if k == 'pair_v2']
    solver_summary = {}
    for reg_name, plan_m, rx_m in regimes:
        rows = []
        for g in dev_f50:
            slots = a.slots(g)
            for seed, net in jobs:
                rows.append(run_solver_episode(g, slots, model, net, plan_m, rx_m, K=5))
        s = summarize_rows(rows)
        solver_summary[reg_name] = s
        print(
            f"pair_v2_K5r[{reg_name:15s}] | U={s['u100']:.4f} | gIoU={s['giou']:.3f}% nIoU={s['niou']:.3f}% "
            f"| dualTX={s['dual_tx']}/{s['active']} ({s['dual_tx_pct']:.1f}%) "
            f"| pEff={s['priv_eff_pct']:.1f}% | out={s['out_c']}/{s['out_p']} "
            f"| C_ok={s['c_ok']}/{s['c_tot']} ({s['c_pass']:.1f}%) "
            f"| P_ok={s['p_ok']}/{s['p_tot']} ({s['p_pass']:.1f}%)",
            flush=True,
        )

    # P1: Power split sweep on slot 0
    sweeps = []
    for g in dev_f50:
        slots = a.slots(g)
        a.encode(model, g)
        sw = power_sweep_slot0(g, slots[0])
        if sw is not None:
            sweeps.append(sw)
    print(f'\n=== P1 Power-Split Sweep (slot 0, n={len(sweeps)} scenes) ===', flush=True)
    sh_alpha = np.array([x['shannon']['alpha_star'] for x in sweeps])
    fb_alpha = np.array([x['fbl']['alpha_star'] for x in sweeps])
    sh_mix = sum(x['shannon']['mixed_beats_both'] for x in sweeps)
    fb_mix = sum(x['fbl']['mixed_beats_both'] for x in sweeps)
    sh_gain = np.mean([x['shannon']['u_best_mixed'] - max(x['shannon']['u_pure_c'], x['shannon']['u_pure_p']) for x in sweeps])
    fb_gain = np.mean([x['fbl']['u_best_mixed'] - max(x['fbl']['u_pure_c'], x['fbl']['u_pure_p']) for x in sweeps])
    shifted = sum(abs(a1 - a2) > 1e-6 for a1, a2 in zip(sh_alpha, fb_alpha))
    print(f"alpha* mean: Shannon={sh_alpha.mean():.3f} -> FBL={fb_alpha.mean():.3f} (shifted scenes: {shifted}/{len(sweeps)})", flush=True)
    print(f"Mixed beats both pure: Shannon={sh_mix}/{len(sweeps)} (mean gap {sh_gain:+.4f}) -> FBL={fb_mix}/{len(sweeps)} (mean gap {fb_gain:+.4f})", flush=True)

    payload = dict(
        ma_summary=ma_summary,
        solver_summary=solver_summary,
        p1_summary=dict(
            n=len(sweeps),
            sh_alpha_mean=float(sh_alpha.mean()),
            fb_alpha_mean=float(fb_alpha.mean()),
            shifted_scenes=int(shifted),
            sh_mixed_beats_both=int(sh_mix),
            fb_mixed_beats_both=int(fb_mix),
            sh_mean_gap=float(sh_gain),
            fb_mean_gap=float(fb_gain),
        ),
        sweeps=sweeps,
    )
    out_json = OUT / 'summary.json'
    out_json.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'\nSaved {out_json}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
