"""Small-scale dev-only probes on probe/urllc-headroom:
  Part 1: Unbiased physics-symmetric log power-ratio exploration vs Softmax/Sparsemax (no training)
  Part 2: Lightweight Gauss-Markov / Jakes channel-aging sensitivity (0, 15, 30, 60 km/h, 1 ms lag, no training)

Scope: 21 dev scenes, frame 50 only. Zero edits to frozen files, zero retraining, zero holdout37 scenes.
Run: python -B -m downlink.drl_aging_probe_dev
"""
import json
import numpy as np
import torch
from scipy.special import j0

from .dev6 import a, dev, single
from .fbl_reval_dev import (
    apply_with_mode,
    cand_n_events,
    fbl_cap_cands,
    fbl_transform,
    summarize_rows,
)
from .core_helpers import sparse
from .qos_lexico_dev import eval_common_cand, eval_pm_cand, reference, utility

OUT = a.OUT / 'drl_aging_probe'
F_C = 4.0e9       # Frozen carrier frequency: 4 GHz
C_LIGHT = 3.0e8
T_LAG = 1.0e-3    # 1-slot (1 ms) feedback lag


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def part1_exploration(dev_f50, model):
    """Compare 5 random action parameterizations on slot 0 (32 draws x 21 scenes = 672 each)."""
    schemes = ('softmax', 'sparsemax', 'log_ratio_soft', 'log_ratio_sparse', 'log_ratio_sparse_fbl')
    buckets = {k: [] for k in schemes}

    for g in dev_f50:
        sc = g[0]['sc']
        n_users = len(g)
        slots = a.slots(g)
        a.encode(model, g)
        H, G, post = slots[0]
        h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, 0)))
        tab = reference(g)
        st0 = a.empty(g)

        def eval_p(p, use_fbl=False):
            ids = np.flatnonzero(p[1:] > 1e-12).tolist()
            if not ids:
                c, w = eval_common_cand(h, var, S)
                m = 'C'
            else:
                m = 'M' if p[0] > 1e-12 else 'P'
                c, w = eval_pm_cand(h, var, S, p, ids, m)
            if use_fbl:
                c = (c[0], c[1], fbl_transform(c[2], cand_n_events(m, ids, n_users)), c[3])
            act = a.select(g, st0, 'CPM', [c])
            if not act:
                return 0.0, False, False
            after, _, r, _ = apply_with_mode(st0, {}, act, 'CPM', w, G, 0, 'fbl' if use_fbl else 'shannon')
            u = float(100.0 * utility(tab, after[0]))
            tx = bool(r.get('sent_c', 0) > 0 and r.get('sent_p', 0) > 0)
            rx = bool(r.get('rx_c', 0) > 0 and r.get('rx_p', 0) > 0)
            return u, tx, rx

        base_sh = eval_p(np.eye(n_users + 1)[0], use_fbl=False)[0]
        base_fb = eval_p(np.eye(n_users + 1)[0], use_fbl=True)[0]

        rng_x = np.random.default_rng([73, sc])
        rng_z = np.random.default_rng([97, sc])
        xs = rng_x.normal(size=(32, n_users + 1))
        zs = rng_z.uniform(-6.0, 6.0, size=32)  # Symmetric around z=0 (P_c = P_p)

        for x, z in zip(xs, zs):
            # 1. Baseline softmax
            p = softmax(x)
            u, tx, rx = eval_p(p, False)
            buckets['softmax'].append((sc, u, base_sh, tx, rx))

            # 2. Baseline sparsemax
            p = sparse(x)
            u, tx, rx = eval_p(p, False)
            buckets['sparsemax'].append((sc, u, base_sh, tx, rx))

            # 3. Log power-ratio (symmetric z in [-6, 6]) + softmax user split
            pc = 1.0 / (1.0 + np.exp(z))
            pp = 1.0 - pc
            wu = softmax(x[1:])
            p = np.concatenate([[pc], pp * wu])
            u, tx, rx = eval_p(p, False)
            buckets['log_ratio_soft'].append((sc, u, base_sh, tx, rx))

            # 4. Log power-ratio (symmetric z in [-6, 6]) + sparsemax user split
            wu_s = sparse(x[1:])
            p_s = np.concatenate([[pc], pp * wu_s])
            u, tx, rx = eval_p(p_s, False)
            buckets['log_ratio_sparse'].append((sc, u, base_sh, tx, rx))

            # 5. Same as 4, evaluated with FBL pre-packing + FBL decode
            u, tx, rx = eval_p(p_s, True)
            buckets['log_ratio_sparse_fbl'].append((sc, u, base_fb, tx, rx))

    summary = {}
    print('=== Part 1: Unbiased Power-Parameterization Exploration (21 dev scenes x 32 = 672 draws) ===', flush=True)
    for k in schemes:
        arr = buckets[k]
        n = len(arr)
        dtx = sum(1 for r in arr if r[3])
        drx = sum(1 for r in arr if r[4])
        win = sum(1 for r in arr if r[4] and r[1] > r[2] + 1e-10)
        mean_diff = float(np.mean([r[1] - r[2] for r in arr]))
        # Per-scene best draw minus Common
        by_sc = {}
        for sc, u, b, tx, rx in arr:
            by_sc.setdefault(sc, []).append(u - b)
        best_mean = float(np.mean([max(v) for v in by_sc.values()]))
        summary[k] = dict(
            n=n, dual_tx=dtx, dual_rx=drx,
            dual_rx_beats_common=win,
            win_pct=100.0 * win / n,
            mean_diff_vs_common=mean_diff,
            best_of_32_diff_vs_common=best_mean,
        )
        print(
            f"{k:22s} | dualTX={dtx:3d} ({100*dtx/n:4.1f}%) | dualRX={drx:3d} ({100*drx/n:4.1f}%) "
            f"| win>C={win:3d} ({100*win/n:5.2f}%) | mean_d={mean_diff:+.4f} | best32_d={best_mean:+.4f}",
            flush=True,
        )
    return summary


def age_channel(G, rho, rng):
    """Apply Gauss-Markov phase/fading decorrelation conserving per-entry expected power."""
    if rho >= 1.0 - 1e-12:
        return G
    # Match complex variance per entry to |G|^2
    mag = np.abs(G)
    noise = (rng.normal(size=G.shape) + 1j * rng.normal(size=G.shape)) / np.sqrt(2.0) * mag
    return rho * G + np.sqrt(max(0.0, 1.0 - rho * rho)) * noise


def run_ma_aged(g, slots, pol, plan_mode, rx_mode, rho, rng):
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
        G_aged = age_channel(G, rho, rng)
        st, led, r, chk = apply_with_mode(st, led, act, pol, w, G_aged, t, rx_mode)
        sc_b = r.get('sent_c', 0); sp_b = r.get('sent_p', 0)
        sent_c += sc_b; sent_p += sp_b
        eff_c += r.get('eff_c', 0); eff_p += r.get('eff_p', 0)
        out_c += r.get('out_c', 0); out_p += r.get('out_p', 0)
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


def part2_aging(dev_f50, model):
    speeds_kmh = [0, 15, 30, 60]
    policies = [('Common', 'C'), ('SDMA', 'P'), ('Switch', 'CP'), ('RSMA', 'CPM')]
    results = {}
    print('\n=== Part 2: Channel Aging Sensitivity (4 GHz, 1 ms lag, 21 dev scenes, no retrain) ===', flush=True)
    for v in speeds_kmh:
        fd = (v / 3.6) * F_C / C_LIGHT
        rho = float(abs(j0(2.0 * np.pi * fd * T_LAG)))
        print(f'\n-- Speed={v:2d} km/h | f_D={fd:5.1f} Hz | rho={rho:.4f} --', flush=True)
        results[str(v)] = dict(fd_hz=fd, rho=rho, shannon={}, fbl={})
        for reg, pm, rm in [('shannon', 'shannon', 'shannon'), ('fbl', 'fbl', 'fbl')]:
            for pol_name, pol_code in policies:
                rows = []
                for g in dev_f50:
                    slots = a.slots(g)
                    a.encode(model, g)
                    rng = np.random.default_rng([2026, v, g[0]['sc']])
                    rows.append(run_ma_aged(g, slots, pol_code, pm, rm, rho, rng))
                s = summarize_rows(rows)
                results[str(v)][reg][pol_name] = s
                print(
                    f"[{reg:7s}] {pol_name:6s} | U={s['u100']:.4f} | gIoU={s['giou']:.3f}% nIoU={s['niou']:.3f}% "
                    f"| C_ok={s['c_pass']:.1f}% P_ok={s['p_pass']:.1f}% | out={s['out_c']}/{s['out_p']}",
                    flush=True,
                )
    return results


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    model, gs = dev()
    dev_f50 = [g for g in gs if g[0]['fr'] == 50]
    assert len(dev_f50) == 21
    p1 = part1_exploration(dev_f50, model)
    p2 = part2_aging(dev_f50, model)
    out_file = OUT / 'summary.json'
    out_file.write_text(json.dumps(dict(part1_exploration=p1, part2_aging=p2), indent=2), encoding='utf-8')
    print(f'\nSaved {out_file}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
