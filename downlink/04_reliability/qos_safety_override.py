"""Single-variable ablation on explore/urllc-qos: slot-5 safety-box bypass of gain<=0 filter.

Tests `slack1_override` vs `slack1` vs `orig` across ALL 105 dev snapshots:
in slot 5 (t==4) only, undelivered critical boxes (j==1) are added to the priority
tier even when ExtraTrees predicted o['base'][1] <= o['base'][0] (with gain=0.0 so
they do not subtract predicted utility). Zero retraining, zero edits to frozen files,
0 holdout scenes touched.

Run: python -B -m downlink.qos_safety_override
"""
from unittest.mock import patch
import collections
import numpy as np
from scipy.stats import t as student, binomtest, wilcoxon
from .dev6 import D as frozen, a, episode, network, paths, single, digest, dev, read, save
from .qos_requests import requests
from .qos_boxfirst import make_boxfirst_builder, summarize

OUT = a.OUT / 'qos_safety_override'


def make_override_builder(orig_builder, crit_set):
    """Add undelivered critical boxes (j==1) with non-positive predicted gain to priority tier."""
    def wrapped(group, done, parts, levels, sem_mode):
        orders = orig_builder(group, done, parts, levels, sem_mode)
        # Collect missing critical box records (not yet delivered, left > 0)
        pub_map = collections.defaultdict(list)
        priv_add = [[] for _ in group]
        existing_pub = {(k, j, left) for (k, j, left), _ in orders[0]}
        existing_priv = [{(k, j, left) for (k, j, left), _ in orders[u + 1]} for u in range(len(group))]
        for u, s in enumerate(group):
            for k, o in s['o'].items():
                if (u, k) not in crit_set:
                    continue
                old = done[u].get(k, 0)
                if old != 0:
                    continue
                # Check if j==1 was skipped due to gain <= 0
                left = int(o['c'][1]) - parts[u].get((k, 1), 0)
                if left <= 0:
                    continue
                key = (k, 1, left)
                if key not in existing_priv[u]:
                    priv_add[u].append((key, [(u, 0.0)]))
                if key not in existing_pub:
                    pub_map[key].append((u, 0.0))
        # Merge into public stream (append missing users if key already exists? no, key only in pub_map if absent)
        pub_all = list(orders[0]) + list(pub_map.items())
        # Also if an existing public box key exists, we ensure any missing crit user for that key is included
        pub_new = []
        for (k, j, left), users in pub_all:
            if j == 1:
                u_set = {u for u, _ in users}
                extra = []
                for u, s in enumerate(group):
                    if (u, k) in crit_set and done[u].get(k, 0) == 0 and u not in u_set:
                        o_u = s['o'].get(k)
                        if o_u is not None and int(o_u['c'][1]) - parts[u].get((k, 1), 0) == left:
                            extra.append((u, 0.0))
                if extra:
                    users = list(users) + extra
            pub_new.append(((k, j, left), users))

        def pub_prio(item):
            (k, j, _left), users = item
            if j == 1 and any((u, k) in crit_set and done[u].get(k, 0) == 0 for u, _ in users):
                return 0
            return 1

        out = [sorted(pub_new, key=pub_prio)]
        for u in range(len(group)):
            lst = list(orders[u + 1]) + priv_add[u]
            def priv_prio(item, u=u):
                (k, j, _left), _users = item
                if j == 1 and (u, k) in crit_set and done[u].get(k, 0) == 0:
                    return 0
                return 1
            out.append(sorted(lst, key=priv_prio))
        return out
    return wrapped


def trace_arm(g, slots, model, job, req, arm):
    label, kind, net, seed, K, refine_flag = job
    crit_set = {(r['car'], r['obj']) for r in req}
    seen = [dict(attempt=[], rx=[], first=None, level=None) for _ in req]
    idx = {(r['car'], r['obj']): i for i, r in enumerate(req)}
    orig_apply = a.apply
    orig_builder = a.ref.build_orders_v2
    bf_builder = make_boxfirst_builder(orig_builder, crit_set)
    ov_builder = make_override_builder(orig_builder, crit_set)
    cur_t = [0]

    def dyn_builder(group, done, parts, levels, sem_mode):
        if cur_t[0] == 4:
            if arm == 'slack1':
                return bf_builder(group, done, parts, levels, sem_mode)
            if arm == 'slack1_override':
                return ov_builder(group, done, parts, levels, sem_mode)
        return orig_builder(group, done, parts, levels, sem_mode)

    def observe(st, ledger, act, pol, w, G, t):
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
    if arm == 'orig':
        with patch.object(a, 'apply', observe):
            rows = episode(g, slots, model, kind, net, seed, K, refine_flag)
    else:
        with patch.object(a, 'apply', observe), patch.object(a.ref, 'build_orders_v2', dyn_builder):
            rows = episode(g, slots, model, kind, net, seed, K, refine_flag)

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


def scene_vals(recs, fn):
    by_sc = collections.defaultdict(list)
    for r in recs:
        by_sc[r['scene']].append(r)
    return sorted(by_sc), np.array([fn(by_sc[sc]) for sc in sorted(by_sc)])


def stats_line(name, a_recs, b_recs, fn):
    _, va = scene_vals(a_recs, fn)
    _, vb = scene_vals(b_recs, fn)
    d = vb - va
    m = float(d.mean())
    hw = float(student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    pos = int((d > 1e-12).sum())
    neg = int((d < -1e-12).sum())
    tie = int(len(d) - pos - neg)
    p_sign = float(binomtest(pos, pos + neg, 0.5).pvalue) if (pos + neg) > 0 else 1.0
    try:
        p_wilc = float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue) if (pos + neg) > 0 else 1.0
    except Exception:
        p_wilc = float('nan')
    return f"{name:6s} {m:+.4f} [{m-hw:+.4f},{m+hw:+.4f}] W/T/L={pos}/{tie}/{neg} sign_p={p_sign:.4f} wilc_p={p_wilc:.4f}"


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
    arms = ['orig', 'slack1', 'slack1_override']
    results = collections.defaultdict(lambda: {arm: [] for arm in arms})
    rng = np.random.default_rng(2028)

    for n, ix in enumerate(rng.permutation(len(gs))):
        g = gs[ix]
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        for j in rng.permutation(len(jobs)):
            job = jobs[j]
            label = job[0]
            for arm in rng.permutation(arms):
                results[label][str(arm)].append(trace_arm(g, slots, model, job, req, str(arm)))
        if (n + 1) % 21 == 0:
            print(f'{n+1}/105 snapshots done', flush=True)

    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        u_new = np.mean([r['U'] for r in results[label]['orig']])
        u_old = np.mean([r[5] for r in dev6_rows[label]])
        assert abs(u_new - u_old) < 1e-6, (label, u_new, u_old)

    def f_u(rs): return float(np.mean([r['U'] for r in rs]))
    def f_g(rs): return float(np.mean([r['glob'] for r in rs]))
    def f_n(rs): return float(np.mean([r['near'] for r in rs]))
    def f_s5(rs): return 100.0 * sum(r['by_slot'][4] for r in rs) / max(sum(r['n_req'] for r in rs), 1)
    def f_c5(rs): return 100.0 * sum(r['car_all'] for r in rs) / max(sum(r['n_cars_req'] for r in rs), 1)

    lines = ['=== SLOT-5 SAFETY-BOX OVERRIDE ABLATION (ALL 105 DEV SNAPS, 0 HOLDOUT) ===']
    lines.append('method       arm              U*100  glob%  near%  dual%  priv%  DW_s5% SE_s5% DW_car5% SE_car5% absent5% miss(un/lost/pBox/pHull)')
    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        for arm in arms:
            rs = results[label][arm]
            s = summarize(rs)
            _, s5_arr = scene_vals(rs, f_s5)
            _, c5_arr = scene_vals(rs, f_c5)
            lines.append(
                f"{label:12s} {arm:16s} {s['U']:.4f} {s['glob']:.3f} {s['near']:.3f} "
                f"{s['dual_pct']:.2f} {s['priv_pct']:.2f} "
                f"{s['by_slot'][4]:.2f} {s5_arr.mean():.2f} {s['car_all']:.2f} {c5_arr.mean():.2f} "
                f"{s['absent']:.2f} ({s['unsched']}/{s['lost']}/{s['part_box']}/{s['part_hull']})"
            )

    lines.append('\n=== PAIRED 21-SCENE TESTS: slack1_override - slack1 ===')
    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        lines.append(f'[{label}]')
        for nm, fn in [('U', f_u), ('glob%', f_g), ('near%', f_n), ('s5%', f_s5), ('car5%', f_c5)]:
            lines.append('  ' + stats_line(nm, results[label]['slack1'], results[label]['slack1_override'], fn))

    lines.append('\n=== PAIRED 21-SCENE TESTS: slack1_override - orig ===')
    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        lines.append(f'[{label}]')
        for nm, fn in [('U', f_u), ('glob%', f_g), ('s5%', f_s5), ('car5%', f_c5)]:
            lines.append('  ' + stats_line(nm, results[label]['orig'], results[label]['slack1_override'], fn))

    text = '\n'.join(lines)
    (OUT / 'report.txt').write_text(text, encoding='utf-8')
    save(OUT / 'summary.json', {
        label: {arm: summarize(results[label][arm]) for arm in arms}
        for label in results
    })
    print(text)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        run()
