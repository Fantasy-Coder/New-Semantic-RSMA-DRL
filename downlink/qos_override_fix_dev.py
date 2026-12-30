"""Dev-only verification of the outer `active` gate bug fix for slack1_override.

Bug found in audit (alpha_fair.py:11):
  active = any(o['base'][j] > o['base'][d.get(k,0)] and o['rel'] > 0 ...)
When slot 5 (t==4) only has undelivered critical targets with o['base'][1] <= o['base'][0],
`active` evaluates to False and skips the entire slot-5 scheduling and override block.
(On holdout37, this caused 48/75 unscheduled misses.)

This script keeps frozen `alpha_fair.py` (main / solver-dev6-v1) untouched and does NOT
touch or re-run holdout37. It evaluates on the 105 dev snapshots (21 scenes, 6 seeds):
  - orig (sanity-checked against frozen dev6/rows.json)
  - slack1_override (prior buggy outer gate)
  - slack1_override_fixed (outer gate forced True in slot 5 if any critical box undelivered)

Run: python -u -B -m downlink.qos_override_fix_dev
"""
import collections
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .alpha_fair import (
    a,
    clock,
    eval_common_cand,
    eval_pm_cand,
    heuristic_topk,
    learned_topk,
    observe as obs_fn,
    power,
    reference,
    refine,
    utility,
)
from .dev6 import D as frozen, dev, network, paths, read, save, single
from .qos_boxfirst import summarize
from .qos_safety_override import make_override_builder, scene_vals, stats_line
from .qos_screen import requests

OUT = a.OUT / 'qos_override_fix_dev'


@torch.inference_mode()
def episode_fixed(g, slots, model, kind, net, seed, K, arm, crit_set, fix_gate):
    st = a.empty(g)
    led = {}
    tab = None
    rows = []
    gate_overrides = 0
    for t, (H, G, post) in enumerate(slots):
        start = clock()
        if not t:
            a.encode(model, g)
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
        if fix_gate and (not base_active) and crit_undeliv:
            gate_overrides += 1
        active = base_active or (fix_gate and crit_undeliv)
        act = w = None
        change = 0
        if active and kind == 'RSMA':
            cs, ws = a.fast(g, H, post, t, 'CPM', legacy8=False)
            act = a.select(g, st, 'CPM', cs)
            if act:
                w = ws[act[2]].copy()
        elif active:
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            c, w = eval_common_cand(h, var, S)
            cs = [c]
            ws = [w]
            ps = [None]
            if net is not None:
                x = obs_fn(g, st, H, t)
                props = (
                    [
                        (*power(j, z, len(g)), 'M' if j > 31 else 'P')
                        for j, z in learned_topk(net, x[None], K)
                    ]
                    if x is not None
                    else []
                )
            else:
                props = heuristic_topk(g, st, H, K) if kind == 'heur95' else []
            for p, ids, m in props:
                ci, wi = eval_pm_cand(h, var, S, p, ids, m)
                cs.append((*ci[:3], len(ws)))
                ws.append(wi)
                ps.append(p)
            act = a.select(g, st, 'CPM', cs)
            if act:
                ix = act[2]
                w = ws[ix]
                if arm and act[3][-1] == 'M':
                    act, w, change = refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
        a.wire(g, act)
        ms = (clock() - start) / 1e6
        st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
        if tab is None:
            tab = reference(g)
        scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
        rows.append([
            g[0]['sc'], g[0]['fr'], seed, arm, t,
            100 * utility(tab, st[0]),
            100 * np.mean([u for u, v in scores]),
            100 * np.mean([v for u, v in scores if v is not None]),
            ms if active else 0,
            change,
            *[r.get(k, 0) for k in ['sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p']],
            len(g),
        ])
    return rows, gate_overrides


def trace_arm_fix(g, slots, model, job, req, arm_name):
    label, kind, net, seed, K, refine_flag = job
    crit_set = {(r['car'], r['obj']) for r in req}
    seen = [dict(attempt=[], rx=[], first=None, level=None) for _ in req]
    idx = {(r['car'], r['obj']): i for i, r in enumerate(req)}
    orig_apply = a.apply
    orig_builder = a.ref.build_orders_v2
    ov_builder = make_override_builder(orig_builder, crit_set)
    cur_t = [0]
    fix_gate = (arm_name == 'slack1_override_fixed')

    def dyn_builder(group, done, parts, levels, sem_mode):
        if cur_t[0] == 4 and arm_name in ('slack1_override', 'slack1_override_fixed'):
            return ov_builder(group, done, parts, levels, sem_mode)
        return orig_builder(group, done, parts, levels, sem_mode)

    def observe_step(st, ledger, act, pol, w, G, t):
        after = orig_apply(st, ledger, act, pol, w, G, t)
        cur_t[0] = t + 1
        if not act:
            return after
        packets = act[1]
        actual = a.ar.rates(G[None], w[None], a.RES)[0, 0]
        for size, items, common in packets:
            for u, k, j, take, left in items:
                if (u, k) not in idx:
                    continue
                rec = seen[idx[u, k]]
                if rec['first'] is not None:
                    continue
                ev = [t + 1, j, int(common), take]
                rec['attempt'].append(ev)
                if packets[0][0] <= actual[u, 0] and (common or size <= actual[u, 1]):
                    rec['rx'].append(ev)
        for (u, k), i in idx.items():
            if k in after[0][0][u] and seen[i]['first'] is None:
                seen[i].update(first=t + 1, level=after[0][0][u][k])
        return after

    cur_t[0] = 0
    if arm_name == 'orig':
        with patch.object(a, 'apply', observe_step):
            rows, g_ov = episode_fixed(g, slots, model, kind, net, seed, K, refine_flag, crit_set, False)
    else:
        with patch.object(a, 'apply', observe_step), patch.object(a.ref, 'build_orders_v2', dyn_builder):
            rows, g_ov = episode_fixed(g, slots, model, kind, net, seed, K, refine_flag, crit_set, fix_gate)

    by_slot = [0] * 5
    cars_with_req = {}
    absent_tot = absent_done = 0
    unsched = lost = part_box = part_hull = 0
    for rec, r in zip(seen, req):
        u = r['car']
        cars_with_req.setdefault(u, []).append(rec['first'] is not None)
        is_absent = (r['local_points'] == 0)
        if is_absent:
            absent_tot += 1
        if rec['first'] is not None:
            for sl in range(rec['first'] - 1, 5):
                by_slot[sl] += 1
            if is_absent:
                absent_done += 1
        elif rec['rx']:
            if rec['rx'][-1][1] == 1:
                part_box += 1
            else:
                part_hull += 1
        elif rec['attempt']:
            lost += 1
        else:
            unsched += 1

    return dict(
        scene=int(g[0]['sc']), frame=int(g[0]['fr']), seed=int(seed),
        U=float(np.mean([rr[5] for rr in rows])),
        glob=float(np.mean([rr[6] for rr in rows])),
        near=float(np.mean([rr[7] for rr in rows])),
        dual_tx=int(sum(1 for rr in rows if rr[10] > 0 and rr[11] > 0)),
        dual_rx=int(sum(1 for rr in rows if rr[14] > 0 and rr[15] > 0)),
        eff_c=int(sum(rr[12] for rr in rows)),
        eff_p=int(sum(rr[13] for rr in rows)),
        act_ms=[rr[8] for rr in rows if rr[8] > 0],
        n_req=len(req), by_slot=by_slot,
        car_all=sum(1 for vs in cars_with_req.values() if all(vs)),
        n_cars_req=len(cars_with_req),
        absent_tot=absent_tot, absent_done=absent_done,
        unsched=unsched, lost=lost, part_box=part_box, part_hull=part_hull,
        n_slots=len(rows),
        gate_overrides=g_ov,
    )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    dev6_rows = read(frozen / 'rows.json')
    jobs = [
        ('Common', 'Common', None, -1, 1, 0),
        ('RSMA', 'RSMA', None, -1, 1, 0),
        ('heur95_K5r', 'heur95', None, -1, 5, 1),
    ]
    for kind, i, path in paths():
        if kind == 'bc':
            jobs.append(('bc_K5r', kind, network(path), i, 5, 1))
        elif kind == 'pair_v2':
            net = network(path)
            jobs.append(('pair_v2_K2r', kind, net, i, 2, 1))
            jobs.append(('pair_v2_K5r', kind, net, i, 5, 1))

    model, gs = dev()
    assert len(gs) == 105
    arms = ['orig', 'slack1_override', 'slack1_override_fixed']
    results = collections.defaultdict(lambda: {arm: [] for arm in arms})
    rng = np.random.default_rng(2030)

    for n, ix in enumerate(rng.permutation(len(gs))):
        g = gs[ix]
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        for j in rng.permutation(len(jobs)):
            job = jobs[j]
            label = job[0]
            for arm in rng.permutation(arms):
                results[label][str(arm)].append(trace_arm_fix(g, slots, model, job, req, str(arm)))
        if (n + 1) % 21 == 0:
            print(f'{n+1}/105 dev snapshots done', flush=True)

    labels = ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']
    for label in labels:
        u_new = np.mean([r['U'] for r in results[label]['orig']])
        u_old = np.mean([r[5] for r in dev6_rows[label]])
        assert abs(u_new - u_old) < 1e-6, (label, u_new, u_old)

    def f_u(rs): return float(np.mean([r['U'] for r in rs]))
    def f_g(rs): return float(np.mean([r['glob'] for r in rs]))
    def f_s5(rs): return 100.0 * sum(r['by_slot'][4] for r in rs) / max(sum(r['n_req'] for r in rs), 1)
    def f_c5(rs): return 100.0 * sum(r['car_all'] for r in rs) / max(sum(r['n_cars_req'] for r in rs), 1)

    lines = [
        '=== DEV 105-SNAPSHOT OUTER ACTIVE-GATE FIX VERIFICATION (0 holdout scenes touched) ===',
        'Parity check vs frozen dev6/rows.json: PASSED (<1e-6) for all 6 methods on `orig`.',
        'method       arm                   U*100  glob%  near%  dual%  priv%  DW_s5% SE_s5% DW_car5% SE_car5% absent5% gate_ov miss(un/lost/pBox/pHull)',
    ]
    for label in labels:
        for arm in arms:
            rs = results[label][arm]
            s = summarize(rs)
            _, s5_arr = scene_vals(rs, f_s5)
            _, c5_arr = scene_vals(rs, f_c5)
            g_ov = sum(r['gate_overrides'] for r in rs)
            lines.append(
                f"{label:12s} {arm:21s} {s['U']:.4f} {s['glob']:.3f} {s['near']:.3f} "
                f"{s['dual_pct']:.2f} {s['priv_pct']:.2f} "
                f"{s['by_slot'][4]:.2f} {s5_arr.mean():.2f} {s['car_all']:.2f} {c5_arr.mean():.2f} "
                f"{s['absent']:.2f} {g_ov:7d} ({s['unsched']}/{s['lost']}/{s['part_box']}/{s['part_hull']})"
            )

    lines.append('\n=== PAIRED 21-SCENE TESTS: slack1_override_fixed - slack1_override ===')
    for label in labels:
        lines.append(f'[{label}]')
        for nm, fn in [('U', f_u), ('glob%', f_g), ('s5%', f_s5), ('car5%', f_c5)]:
            lines.append('  ' + stats_line(nm, results[label]['slack1_override'], results[label]['slack1_override_fixed'], fn))

    text = '\n'.join(lines)
    (OUT / 'report.txt').write_text(text, encoding='utf-8')
    save(OUT / 'summary.json', {
        'summary': {
            label: {
                arm: {
                    **summarize(results[label][arm]),
                    'gate_overrides': int(sum(r['gate_overrides'] for r in results[label][arm])),
                }
                for arm in arms
            }
            for label in labels
        }
    })
    print(text, flush=True)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        run()
