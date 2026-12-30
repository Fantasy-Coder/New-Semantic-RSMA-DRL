"""Tightened FBL control on DEV 21 scenes (frame 50) on probe/urllc-headroom.

Tests whether the RSMA < Switch gap observed in fbl_reval_dev.py was caused by:
  1. Over-conservative pre-packing decoding-event budget (C: U, P: |ids|, M: U+|ids|)
     vs. exact fixed-point event budget matching actual packed recipients
  2. Absence of online power refinement for pair_v2_K5r

Also logs per-scene RSMA - Switch paired differences under shannon_shannon vs fbl_fbl vs fbl_exact.
Zero edits to frozen modules, zero retraining, zero holdout37 scenes touched.

Run: python -B -m downlink.fbl_tight_dev
"""
import json
import numpy as np
import torch

from .dev6 import a, dev, single, network, paths
from .fbl_reval_dev import (
    OUT,
    apply_with_mode,
    cand_n_events,
    fbl_cap_cands,
    fbl_transform,
    summarize_rows,
)
from .qos_lexico_dev import (
    eval_common_cand,
    eval_pm_cand,
    learned_topk,
    obs_fn,
    power,
    reference,
    utility,
)


def exact_n_events_from_act(act):
    if not act:
        return 0
    pk = act[1]
    c_size = pk[0][0]
    private = {items[0][0]: size for size, items, is_c in pk if not is_c and size}
    users = {it[0] for size, items, is_c in pk for it in items}
    return len(private) + len(users) * int(c_size > 0)


def select_fbl_exact(g, st, pol, raw_cands, n_users):
    """Per-candidate fixed-point exact decoding-event FBL budget before selection.

    Starts from conservative n_ev = cand_n_events(mode, ids, n_users).
    Once packed, computes actual decoding events n_actual <= n_ev; if smaller,
    re-evaluates that single candidate with n_actual (at most 2 passes, strictly monotonic).
    """
    best_act = None
    best_key = None
    for cand in raw_cands:
        mode, ids, raw_cap, idx = cand
        if mode not in pol:
            continue
        n_ev = cand_n_events(mode, ids, n_users)
        act = None
        for _ in range(3):
            fcap = fbl_transform(raw_cap, n_ev)
            act = a.select(g, st, pol, [(mode, ids, fcap, idx)])
            if act is None:
                break
            n_act = exact_n_events_from_act(act)
            if n_act == 0 or n_act >= n_ev:
                break
            n_ev = n_act
        if act is not None:
            key = act[0]  # (gain, progress)
            if best_key is None or key > best_key:
                best_key = key
                best_act = act
    return best_act


def refine_fbl(g, st, h, var, S, p, ids, act, w, plan_mode):
    """Single-step common/private power refinement matching alpha_fair.refine, under FBL."""
    n_users = len(g)
    alphas = np.linspace(0.05, 0.95, 19)
    p_sum = max(float(p[1:].sum()), 1e-12)
    best_act = act
    best_w = w
    best_key = act[0]
    changed = 0
    for alpha in alphas:
        pn = np.zeros_like(p)
        pn[0] = alpha
        pn[1:] = p[1:] * ((1.0 - alpha) / p_sum)
        c_new, w_new = eval_pm_cand(h, var, S, pn, ids, 'M')
        if plan_mode == 'fbl':
            c_new = (c_new[0], c_new[1], fbl_transform(c_new[2], cand_n_events('M', ids, n_users)), c_new[3])
            cand_act = a.select(g, st, 'CPM', [c_new])
        elif plan_mode == 'fbl_exact':
            cand_act = select_fbl_exact(g, st, 'CPM', [c_new], n_users)
        else:
            cand_act = a.select(g, st, 'CPM', [c_new])
        if cand_act is not None and cand_act[0] > best_key:
            best_key = cand_act[0]
            best_act = cand_act
            best_w = w_new
            changed = 1
    return best_act, best_w, changed


def run_ma_ep(g, slots, pol, plan_mode, rx_mode):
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
                act = a.select(g, st, pol, fbl_cap_cands(cs, n_users))
            elif plan_mode == 'fbl_exact':
                act = select_fbl_exact(g, st, pol, cs, n_users)
            else:
                act = a.select(g, st, pol, cs)
            if act:
                w = ws[act[2]].copy()
        st, led, r, chk = apply_with_mode(st, led, act, pol, w, G, t, rx_mode)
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


@torch.inference_mode()
def run_solver_ep(g, slots, model, net, plan_mode, rx_mode, use_refine=True, K=5):
    st = a.empty(g)
    led = {}
    n_users = len(g)
    sent_c = sent_p = eff_c = eff_p = out_c = out_p = 0
    dual_tx = dual_rx = active_slots = 0
    c_ok = c_tot = p_ok = p_tot = 0
    changed_tot = 0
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
            cs = [c]; ws = [w0]; ps = [None]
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
                    ps.append(p)
            if plan_mode == 'fbl':
                act = a.select(g, st, 'CPM', fbl_cap_cands(cs, n_users))
            elif plan_mode == 'fbl_exact':
                act = select_fbl_exact(g, st, 'CPM', cs, n_users)
            else:
                act = a.select(g, st, 'CPM', cs)
            if act:
                ix = act[2]
                w = ws[ix].copy()
                if use_refine and act[3][-1] == 'M':
                    act, w, ch = refine_fbl(g, st, h, var, S, ps[ix], cs[ix][1], act, w, plan_mode)
                    changed_tot += ch
        st, led, r, chk = apply_with_mode(st, led, act, 'CPM', w, G, t, rx_mode)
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
        changed=changed_tot,
    )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    model, gs = dev()
    dev_f50 = [g for g in gs if g[0]['fr'] == 50]
    assert len(dev_f50) == 21

    ma_rows = {}
    ma_summary = {}
    for reg_name, plan_m, rx_m in [
        ('shannon_shannon', 'shannon', 'shannon'),
        ('fbl_cons', 'fbl', 'fbl'),
        ('fbl_exact', 'fbl_exact', 'fbl'),
    ]:
        ma_rows[reg_name] = {}
        ma_summary[reg_name] = {}
        print(f'\n=== MA Tight Control: {reg_name} ===', flush=True)
        for pol_name, pol_code in [('Common', 'C'), ('Switch', 'CP'), ('RSMA', 'CPM')]:
            rows = []
            for g in dev_f50:
                slots = a.slots(g)
                a.encode(model, g)
                rows.append(run_ma_ep(g, slots, pol_code, plan_m, rx_m))
            ma_rows[reg_name][pol_name] = rows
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

    print('\n=== Paired RSMA - Switch (21 dev scenes, U*100) ===', flush=True)
    paired = {}
    for reg_name in ('shannon_shannon', 'fbl_cons', 'fbl_exact'):
        diffs = [
            (r['sc'], r['u100'] - s['u100'])
            for r, s in zip(ma_rows[reg_name]['RSMA'], ma_rows[reg_name]['Switch'])
        ]
        vals = np.array([d for _, d in diffs])
        wins = int(np.sum(vals > 1e-9))
        ties = int(np.sum(np.abs(vals) <= 1e-9))
        losses = int(np.sum(vals < -1e-9))
        biggest = sorted(diffs, key=lambda x: x[1])[:3]
        best = sorted(diffs, key=lambda x: -x[1])[:3]
        paired[reg_name] = dict(
            mean=float(vals.mean()),
            median=float(np.median(vals)),
            w_t_l=[wins, ties, losses],
            worst3=[[int(sc), float(v)] for sc, v in biggest],
            best3=[[int(sc), float(v)] for sc, v in best],
        )
        print(
            f"{reg_name:15s} | mean={vals.mean():+.4f} med={np.median(vals):+.4f} "
            f"| W/T/L={wins}/{ties}/{losses} "
            f"| worst3={[(sc, round(v, 3)) for sc, v in biggest]} "
            f"| best3={[(sc, round(v, 3)) for sc, v in best]}",
            flush=True,
        )

    print('\n=== pair_v2_K5r (6 seeds, refine=True) ===', flush=True)
    jobs = [(i, network(p)) for k, i, p in paths() if k == 'pair_v2']
    solver_summary = {}
    for reg_name, plan_m, rx_m, use_ref in [
        ('shannon_shannon_ref', 'shannon', 'shannon', True),
        ('fbl_cons_ref', 'fbl', 'fbl', True),
        ('fbl_exact_ref', 'fbl_exact', 'fbl', True),
    ]:
        rows = []
        for g in dev_f50:
            slots = a.slots(g)
            for seed, net in jobs:
                rows.append(run_solver_ep(g, slots, model, net, plan_m, rx_m, use_refine=use_ref, K=5))
        s = summarize_rows(rows)
        s['changed'] = int(sum(r['changed'] for r in rows))
        solver_summary[reg_name] = s
        print(
            f"{reg_name:20s} | U={s['u100']:.4f} | gIoU={s['giou']:.3f}% nIoU={s['niou']:.3f}% "
            f"| dualTX={s['dual_tx']}/{s['active']} ({s['dual_tx_pct']:.1f}%) "
            f"| pEff={s['priv_eff_pct']:.1f}% | out={s['out_c']}/{s['out_p']} "
            f"| C_ok={s['c_pass']:.1f}% P_ok={s['p_pass']:.1f}% | ref_chg={s['changed']}",
            flush=True,
        )

    out_path = OUT / 'tight_summary.json'
    out_path.write_text(
        json.dumps(dict(ma_summary=ma_summary, paired=paired, solver_summary=solver_summary), indent=2),
        encoding='utf-8',
    )
    print(f'\nSaved {out_path}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
