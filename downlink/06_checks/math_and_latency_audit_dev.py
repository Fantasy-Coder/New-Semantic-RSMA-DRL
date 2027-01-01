"""Dev-only math-consistency audit & CPU latency micro-breakdown (0 holdout scenes touched).

Checks the two exact items flagged in GPT's review:
  1. Strict lexicographic power refinement (`refine_lexico`) vs prior `qos_lexico_dev` refine
     (counts exact slots where candidate ranking differs, plus box j==1 vs hull j==2 completion).
  2. Exact single-thread CPU latency micro-breakdown of `pair_v2_K5r` (overall and 5-car):
     encode (slot 0), observe, net_topk, post, beam_cap, select, refine, wire.

Strictly DEV ONLY (21 scenes, 105 snapshots, legacy8=False, zero retraining, zero edits to main).
Run: python -u -B -m downlink.math_and_latency_audit_dev
"""
import collections
from time import perf_counter_ns as clock
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .alpha_fair import (
    a,
    eval_common_cand,
    eval_pm_cand,
    learned_topk,
    observe as obs_fn,
    power,
    refine,
)
from .dev6 import dev, network, paths, save, single
from .qos_boxfirst import summarize
from .qos_lexico_dev import make_lexico_selector
from .qos_safety_override import make_override_builder
from .qos_requests import requests

OUT = a.OUT / 'math_and_latency_audit_dev'


def refine_lexico(g, st, h, var, S, p, ids, act, w, lex_select, count_crit_done):
    q = np.tile(p, (2, 1))
    q[:, 0] *= [0.5, 2.0]
    q /= q.sum(1, keepdims=True)
    W = a.ar.beams(h, var, q, True)
    R = np.partition(a.ar.rates(S, W, a.RES), 2, axis=0)[2]
    alt = lex_select(g, st, [('M', ids, R[i], i) for i in range(2)], 'CPM', (1, 2), 'nofb_rel')
    if alt:
        k_alt = (count_crit_done(alt, st[0]), alt[0][0], alt[0][1])
        k_act = (count_crit_done(act, st[0]), act[0][0], act[0][1])
        if k_alt > k_act:
            return alt, W[alt[2]], 1
    return act, w, 0


@torch.inference_mode()
def profile_and_audit_snapshot(g, slots, model, net, seed, req):
    crit_set = {(r['car'], r['obj']) for r in req}
    orig_builder = a.ref.build_orders_v2
    ov_builder = make_override_builder(orig_builder, crit_set)
    lex_select = make_lexico_selector(a.ref.select_rsma_action, crit_set, ov_builder)

    def count_crit_done(act, done, include_hull=False):
        if not act:
            return 0
        s = set()
        for _, items, _ in act[1]:
            for u, k, j, take, left in items:
                ok_j = (j in (1, 2)) if include_hull else (j == 1)
                if ok_j and (u, k) in crit_set and done[u].get(k, 0) == 0 and take == left:
                    s.add((u, k))
        return len(s)

    # 1) Exact refine_lexico vs prior refine comparison in slot 5 (seed 0..5)
    st = a.empty(g)
    led = {}
    refine_checked = 0
    refine_diffs = 0
    hull_only_crit_s5 = 0
    timings = []

    for t, (H, G, post) in enumerate(slots):
        tm = dict(n=len(g), t=t, encode=0.0, observe=0.0, net_topk=0.0, post=0.0, beam_cap=0.0, select=0.0, refine=0.0, wire=0.0, total=0.0)
        t_start = clock()
        if not t:
            t0 = clock()
            a.encode(model, g)
            tm['encode'] = (clock() - t0) / 1e6

        base_active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        crit_undeliv = (
            t == 4
            and any(
                d.get(k, 0) == 0
                for u, (s, d) in enumerate(zip(g, st[0]))
                for k in s['o']
                if (u, k) in crit_set
            )
        )
        active = base_active or crit_undeliv
        act = w = None

        if active:
            t0 = clock()
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            tm['post'] = (clock() - t0) / 1e6

            t0 = clock()
            x = obs_fn(g, st, H, t)
            tm['observe'] = (clock() - t0) / 1e6

            t0 = clock()
            props = (
                [
                    (*power(j, z, len(g)), 'M' if j > 31 else 'P')
                    for j, z in learned_topk(net, x[None], 5)
                ]
                if x is not None
                else []
            )
            tm['net_topk'] = (clock() - t0) / 1e6

            t0 = clock()
            c, w = eval_common_cand(h, var, S)
            cs = [c]
            ws = [w]
            ps = [None]
            for p, ids, m in props:
                ci, wi = eval_pm_cand(h, var, S, p, ids, m)
                cs.append((*ci[:3], len(ws)))
                ws.append(wi)
                ps.append(p)
            tm['beam_cap'] = (clock() - t0) / 1e6

            t0 = clock()
            if t == 4:
                act = lex_select(g, st, cs, 'CPM', (1, 2), 'nofb_rel')
            else:
                act = a.select(g, st, 'CPM', cs)
            tm['select'] = (clock() - t0) / 1e6

            if act:
                ix = act[2]
                w = ws[ix]
                if t == 4:
                    c_box = count_crit_done(act, st[0], include_hull=False)
                    c_both = count_crit_done(act, st[0], include_hull=True)
                    if c_both > c_box:
                        hull_only_crit_s5 += (c_both - c_box)
                if act[3][-1] == 'M':
                    t0 = clock()
                    if t == 4:
                        refine_checked += 1
                        # Prior qos_lexico_dev refine (guarded utility-only)
                        with patch.object(a.ref, 'build_orders_v2', ov_builder):
                            act_old, w_old, ch_old = refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
                        if count_crit_done(act_old, st[0]) < count_crit_done(act, st[0]):
                            act_old, w_old, ch_old = act, w, 0
                        # Strict lexicographic refine
                        act_new, w_new, ch_new = refine_lexico(g, st, h, var, S, ps[ix], cs[ix][1], act, w, lex_select, count_crit_done)
                        if (
                            count_crit_done(act_new, st[0]) != count_crit_done(act_old, st[0])
                            or abs(act_new[0][0] - act_old[0][0]) > 1e-12
                            or abs(act_new[0][1] - act_old[0][1]) > 1e-12
                        ):
                            refine_diffs += 1
                        act, w = act_new, w_new
                    else:
                        act, w, _ = refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
                    tm['refine'] = (clock() - t0) / 1e6

        t0 = clock()
        a.wire(g, act)
        tm['wire'] = (clock() - t0) / 1e6
        tm['total'] = (clock() - t_start) / 1e6

        if active:
            timings.append(tm)
        st, led, _ = a.apply(st, led, act, 'CPM', w, G, t)

    return timings, refine_checked, refine_diffs, hull_only_crit_s5


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    model, gs = dev()
    nets = [network(p) for kind, i, p in paths() if kind == 'pair_v2']
    assert len(gs) == 105 and len(nets) == 6

    all_tm = []
    tot_ref_chk = tot_ref_diff = tot_hull_crit = 0
    # Warm up PyTorch
    g0 = gs[0]
    a.encode(model, g0)
    req0, _ = requests(g0)
    profile_and_audit_snapshot(g0, a.slots(g0), model, nets[0], 0, req0)

    for i, g in enumerate(gs, 1):
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        for sd, net in enumerate(nets):
            tms, rc, rd, hc = profile_and_audit_snapshot(g, slots, model, net, sd, req)
            all_tm.extend(tms)
            tot_ref_chk += rc
            tot_ref_diff += rd
            tot_hull_crit += hc
        if i % 21 == 0:
            print(f"{i}/105 dev snapshots audited", flush=True)

    fields = ['encode', 'post', 'observe', 'net_topk', 'beam_cap', 'select', 'refine', 'wire', 'total']
    lines = [
        "=== DEV MATH-CONSISTENCY AUDIT & CPU LATENCY BREAKDOWN (pair_v2_K5r, 6 seeds, 0 holdout touched) ===",
        f"Slot-5 M-action refine checked: {tot_ref_chk}",
        f"  Strict refine_lexico vs prior guarded-refine diffs: {tot_ref_diff} ({100*tot_ref_diff/max(tot_ref_chk,1):.2f}%)",
        f"Slot-5 critical completions via hull (j==2) only (not box j==1): {tot_hull_crit}",
        "",
        "=== LATENCY MICRO-BREAKDOWN: ALL ACTIVE SLOTS (n=" + str(len(all_tm)) + ") [ms] ===",
        f"{'stage':10s} | {'mean':7s} | {'P50':7s} | {'P95':7s} | {'share%':7s}",
    ]
    tot_mean = float(np.mean([x['total'] for x in all_tm]))
    for f in fields:
        vals = [x[f] for x in all_tm]
        lines.append(
            f"{f:10s} | {np.mean(vals):7.3f} | {np.percentile(vals,50):7.3f} | {np.percentile(vals,95):7.3f} | {100*np.mean(vals)/max(tot_mean,1e-9):6.1f}%"
        )

    tm5 = [x for x in all_tm if x['n'] == 5]
    lines.append(f"\n=== LATENCY MICRO-BREAKDOWN: 5-CAR ACTIVE SLOTS (n={len(tm5)}) [ms] ===")
    lines.append(f"{'stage':10s} | {'mean':7s} | {'P50':7s} | {'P95':7s} | {'share%':7s}")
    tot5_mean = float(np.mean([x['total'] for x in tm5])) if tm5 else 1e-9
    for f in fields:
        vals = [x[f] for x in tm5]
        lines.append(
            f"{f:10s} | {np.mean(vals):7.3f} | {np.percentile(vals,50):7.3f} | {np.percentile(vals,95):7.3f} | {100*np.mean(vals)/max(tot5_mean,1e-9):6.1f}%"
        )

    tm_s0 = [x for x in all_tm if x['t'] == 0]
    tm_s14 = [x for x in all_tm if x['t'] > 0]
    lines.append(f"\nSlot-0 total (incl. ExtraTrees encode, n={len(tm_s0)}): mean={np.mean([x['total'] for x in tm_s0]):.3f} ms, P50={np.percentile([x['total'] for x in tm_s0],50):.3f} ms, P95={np.percentile([x['total'] for x in tm_s0],95):.3f} ms")
    lines.append(f"Slot-1..4 total (no encode,            n={len(tm_s14)}): mean={np.mean([x['total'] for x in tm_s14]):.3f} ms, P50={np.percentile([x['total'] for x in tm_s14],50):.3f} ms, P95={np.percentile([x['total'] for x in tm_s14],95):.3f} ms")

    txt = "\n".join(lines)
    (OUT / 'report.txt').write_text(txt, encoding='utf-8')
    save(OUT / 'summary.json', {
        'refine_checked': tot_ref_chk,
        'refine_diffs': tot_ref_diff,
        'hull_only_crit_s5': tot_hull_crit,
        'n_active_slots': len(all_tm),
        'n_5car_active_slots': len(tm5),
        'all_mean_ms': {f: float(np.mean([x[f] for x in all_tm])) for f in fields},
        'all_p50_ms': {f: float(np.percentile([x[f] for x in all_tm], 50)) for f in fields},
        'car5_mean_ms': {f: float(np.mean([x[f] for x in tm5])) for f in fields},
        'car5_p50_ms': {f: float(np.percentile([x[f] for x in tm5], 50)) for f in fields},
    })
    print(txt, flush=True)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        run()
