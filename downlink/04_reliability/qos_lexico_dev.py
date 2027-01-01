"""Level 2 Lexicographic QoS Optimization on DEV ONLY (105 snapshots, 21 scenes, 6 seeds).

Strictly frozen config: legacy8=False, frozen 3-output ExtraTrees, frozen physical layer,
zero retraining, zero edits to frozen files, 0 holdout scenes touched.

Compares 3 arms across Common, RSMA, heur95_K5r, bc_K5r, pair_v2_K2r, pair_v2_K5r:
  1. orig                  : baseline utility/bit packing + utility-only action selection
  2. slack1_override_fixed : slot-5 override priority packing + fixed outer active gate,
                             still selects wireless action by (gain, progress) only
  3. lexico_s5             : Level 2 lexicographic optimization in slot 5:
                               Level 1: max expected completed critical boxes (min deadline violation)
                               Level 2: max expected driving-utility gain (tie-break: partial progress)
                             (Applied to both initial candidate selection and M-action power refinement.)

Run: python -u -B -m downlink.qos_lexico_dev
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
from .open_budget import HEADER
from .qos_boxfirst import summarize
from .qos_safety_override import make_override_builder, scene_vals, stats_line
from .qos_requests import requests

OUT = a.OUT / 'qos_lexico_dev'


def make_lexico_selector(orig_select, crit_set, ov_builder):
    """Wrap select_rsma_action to maximize (crit_done, gain, progress) in slot 5."""
    def select_lexico(group, state, cands, pol, levels, sem_mode):
        done, parts = state
        orders = ov_builder(group, done, parts, levels, sem_mode)
        best_key = None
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
            crit_done = set()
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
                            if j == 1 and (u, k) in crit_set and done[u].get(k, 0) == 0:
                                crit_done.add((u, k))
                        else:
                            progress += take
                if not items and (i >= 0 or mode != 'P'):
                    ok_cand = False
                    break
                packets.append((start - room, items, i < 0))
            if not ok_cand:
                continue
            lex_key = (len(crit_done), gain, progress)
            if best_key is None or lex_key > best_key:
                best_key = lex_key
                best = ((gain, progress), packets, idx, (mode == 'M', joint, mode))
        return best
    return select_lexico


@torch.inference_mode()
def episode_lexico(g, slots, model, kind, net, seed, K, arm, crit_set, arm_name):
    st = a.empty(g)
    led = {}
    tab = None
    rows = []
    fix_gate = arm_name in ('slack1_override_fixed', 'lexico_s5')
    use_lex = (arm_name == 'lexico_s5')
    orig_select_rsma = a.ref.select_rsma_action
    orig_builder = a.ref.build_orders_v2
    ov_builder = make_override_builder(orig_builder, crit_set)
    lex_select = make_lexico_selector(orig_select_rsma, crit_set, ov_builder)

    def count_crit_done(act, done):
        if not act:
            return 0
        s = set()
        for _, items, _ in act[1]:
            for u, k, j, take, left in items:
                if j == 1 and (u, k) in crit_set and done[u].get(k, 0) == 0 and take == left:
                    s.add((u, k))
        return len(s)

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
        active = base_active or (fix_gate and crit_undeliv)
        act = w = None
        change = 0

        def step_select(grp, state, pol, cs):
            if use_lex and t == 4:
                return lex_select(grp, state, cs, pol, (1, 2), 'nofb_rel')
            return a.select(grp, state, pol, cs)

        if active and kind == 'RSMA':
            cs, ws = a.fast(g, H, post, t, 'CPM', legacy8=False)
            act = step_select(g, st, 'CPM', cs)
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
            act = step_select(g, st, 'CPM', cs)
            if act:
                ix = act[2]
                w = ws[ix]
                if arm and act[3][-1] == 'M':
                    if use_lex and t == 4:
                        # Refine power ratio under the same lexicographic objective
                        c0 = count_crit_done(act, st[0])
                        act_r, w_r, ch_r = refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
                        if count_crit_done(act_r, st[0]) >= c0:
                            act, w, change = act_r, w_r, ch_r
                    else:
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
    return rows


def trace_arm_lex(g, slots, model, job, req, arm_name):
    label, kind, net, seed, K, refine_flag = job
    crit_set = {(r['car'], r['obj']) for r in req}
    seen = [dict(attempt=[], rx=[], first=None, level=None) for _ in req]
    idx = {(r['car'], r['obj']): i for i, r in enumerate(req)}
    orig_apply = a.apply
    orig_builder = a.ref.build_orders_v2
    ov_builder = make_override_builder(orig_builder, crit_set)
    cur_t = [0]

    def dyn_builder(group, done, parts, levels, sem_mode):
        if cur_t[0] == 4 and arm_name in ('slack1_override_fixed', 'lexico_s5'):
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
            rows = episode_lexico(g, slots, model, kind, net, seed, K, refine_flag, crit_set, arm_name)
    else:
        with patch.object(a, 'apply', observe_step), patch.object(a.ref, 'build_orders_v2', dyn_builder):
            rows = episode_lexico(g, slots, model, kind, net, seed, K, refine_flag, crit_set, arm_name)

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
    arms = ['orig', 'slack1_override_fixed', 'lexico_s5']
    results = collections.defaultdict(lambda: {arm: [] for arm in arms})
    rng = np.random.default_rng(2031)

    for n, ix in enumerate(rng.permutation(len(gs))):
        g = gs[ix]
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        for j in rng.permutation(len(jobs)):
            job = jobs[j]
            label = job[0]
            for arm in rng.permutation(arms):
                results[label][str(arm)].append(trace_arm_lex(g, slots, model, job, req, str(arm)))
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
        '=== DEV 105-SNAPSHOT LEVEL-2 LEXICOGRAPHIC QOS VERIFICATION (legacy8=False, 0 holdout touched) ===',
        'Parity check vs frozen dev6/rows.json: PASSED (<1e-6) for all 6 methods on `orig`.',
        'method       arm                   U*100  glob%  near%  dual%  priv%  DW_s5% SE_s5% DW_car5% SE_car5% absent5% miss(un/lost/pBox/pHull)',
    ]
    for label in labels:
        for arm in arms:
            rs = results[label][arm]
            s = summarize(rs)
            _, s5_arr = scene_vals(rs, f_s5)
            _, c5_arr = scene_vals(rs, f_c5)
            lines.append(
                f"{label:12s} {arm:21s} {s['U']:.4f} {s['glob']:.3f} {s['near']:.3f} "
                f"{s['dual_pct']:.2f} {s['priv_pct']:.2f} "
                f"{s['by_slot'][4]:.2f} {s5_arr.mean():.2f} {s['car_all']:.2f} {c5_arr.mean():.2f} "
                f"{s['absent']:.2f} ({s['unsched']}/{s['lost']}/{s['part_box']}/{s['part_hull']})"
            )

    lines.append('\n=== PAIRED 21-SCENE TESTS: lexico_s5 - slack1_override_fixed ===')
    for label in labels:
        lines.append(f'[{label}]')
        for nm, fn in [('U', f_u), ('glob%', f_g), ('s5%', f_s5), ('car5%', f_c5)]:
            lines.append('  ' + stats_line(nm, results[label]['slack1_override_fixed'], results[label]['lexico_s5'], fn))

    lines.append('\n=== PAIRED 21-SCENE TESTS: lexico_s5 - orig ===')
    for label in ['RSMA', 'heur95_K5r', 'pair_v2_K5r']:
        lines.append(f'[{label}]')
        for nm, fn in [('U', f_u), ('glob%', f_g), ('s5%', f_s5), ('car5%', f_c5)]:
            lines.append('  ' + stats_line(nm, results[label]['orig'], results[label]['lexico_s5'], fn))

    text = '\n'.join(lines)
    (OUT / 'report.txt').write_text(text, encoding='utf-8')
    # Save full per-snapshot records for reproducibility
    save(OUT / 'records.json', {label: {arm: results[label][arm] for arm in arms} for label in labels})
    save(OUT / 'summary.json', {
        'summary': {label: {arm: summarize(results[label][arm]) for arm in arms} for label in labels}
    })
    print(text, flush=True)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        run()
