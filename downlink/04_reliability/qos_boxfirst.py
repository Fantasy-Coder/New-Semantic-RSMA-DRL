"""Zero-retraining ablation on explore/urllc-qos: original vs critical-box-first packing.

Uses ALL 105 dev snapshots (21 scenes x 5 frames), touches NO holdout scenes,
modifies NO frozen files, and keeps wireless candidates & power refinement identical.
Run: python -B -m downlink.qos_boxfirst
"""
from unittest.mock import patch
import json, collections
import numpy as np
from scipy.stats import t as student
from .dev6 import D as frozen, a, episode, network, paths, single, digest, dev, read, save
from .qos_requests import requests

OUT = a.OUT / 'qos_boxfirst'


def make_boxfirst_builder(orig_builder, crit_set):
    def wrapped(group, done, parts, levels, sem_mode):
        orders = orig_builder(group, done, parts, levels, sem_mode)
        out = []
        for s_idx, lst in enumerate(orders):
            if s_idx == 0:
                def prio(item):
                    (k, j, _left), users = item
                    if j == 1 and any((u, k) in crit_set and done[u].get(k, 0) == 0 for u, _ in users):
                        return 0
                    return 1
            else:
                u = s_idx - 1
                def prio(item, u=u):
                    (k, j, _left), _users = item
                    if j == 1 and (u, k) in crit_set and done[u].get(k, 0) == 0:
                        return 0
                    return 1
            out.append(sorted(lst, key=prio))
        return out
    return wrapped


def trace_episode(g, slots, model, job, req, arm):
    label, kind, net, seed, K, refine_flag = job
    crit_set = {(r['car'], r['obj']) for r in req}
    seen = [dict(attempt=[], rx=[], first=None, level=None) for _ in req]
    idx = {(r['car'], r['obj']): i for i, r in enumerate(req)}
    orig_apply = a.apply
    orig_builder = a.ref.build_orders_v2

    def observe(st, ledger, act, pol, w, G, t):
        after = orig_apply(st, ledger, act, pol, w, G, t)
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
                lvl = after[0][0][u][k]
                seen[i].update(first=t + 1, level=lvl)
        return after

    if arm == 'boxfirst':
        builder = make_boxfirst_builder(orig_builder, crit_set)
        with patch.object(a, 'apply', observe), patch.object(a.ref, 'build_orders_v2', builder):
            rows = episode(g, slots, model, kind, net, seed, K, refine_flag)
    else:
        with patch.object(a, 'apply', observe):
            rows = episode(g, slots, model, kind, net, seed, K, refine_flag)

    # Aggregate per-snapshot QoS counters
    n_req = len(req)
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
        else:
            if rec['rx']:
                last_j = rec['rx'][-1][1]
                if last_j == 1:
                    part_box += 1
                else:
                    part_hull += 1
            elif rec['attempt']:
                lost += 1
            else:
                unsched += 1

    car_all = sum(1 for vs in cars_with_req.values() if all(vs))
    n_cars_req = len(cars_with_req)
    U = float(np.mean([rr[5] for rr in rows]))
    glob = float(np.mean([rr[6] for rr in rows]))
    near = float(np.mean([rr[7] for rr in rows]))
    dual_tx = sum(1 for rr in rows if rr[10] > 0 and rr[11] > 0)
    dual_rx = sum(1 for rr in rows if rr[14] > 0 and rr[15] > 0)
    eff_c = sum(rr[12] for rr in rows)
    eff_p = sum(rr[13] for rr in rows)
    act_ms = [rr[8] for rr in rows if rr[8] > 0]
    return dict(
        scene=int(g[0]['sc']), frame=int(g[0]['fr']), seed=int(seed),
        U=U, glob=glob, near=near,
        dual_tx=int(dual_tx), dual_rx=int(dual_rx),
        eff_c=int(eff_c), eff_p=int(eff_p),
        act_ms=act_ms,
        n_req=n_req, by_slot=by_slot,
        car_all=car_all, n_cars_req=n_cars_req,
        absent_tot=absent_tot, absent_done=absent_done,
        unsched=unsched, lost=lost, part_box=part_box, part_hull=part_hull,
        n_slots=len(rows),
    )


def summarize(records):
    U = np.mean([r['U'] for r in records])
    glob = np.mean([r['glob'] for r in records])
    near = np.mean([r['near'] for r in records])
    n_slots = sum(r['n_slots'] for r in records)
    dual_tx = sum(r['dual_tx'] for r in records)
    dual_rx = sum(r['dual_rx'] for r in records)
    eff_c = sum(r['eff_c'] for r in records)
    eff_p = sum(r['eff_p'] for r in records)
    priv_pct = 100.0 * eff_p / max(eff_c + eff_p, 1)
    ms = [m for r in records for m in r['act_ms']]
    p50, p95 = np.percentile(ms, [50, 95]) if ms else (0.0, 0.0)
    n_req = sum(r['n_req'] for r in records)
    by_slot = [100.0 * sum(r['by_slot'][s] for r in records) / max(n_req, 1) for s in range(5)]
    car_all = 100.0 * sum(r['car_all'] for r in records) / max(sum(r['n_cars_req'] for r in records), 1)
    absent = 100.0 * sum(r['absent_done'] for r in records) / max(sum(r['absent_tot'] for r in records), 1)
    unsched = sum(r['unsched'] for r in records)
    lost = sum(r['lost'] for r in records)
    pbox = sum(r['part_box'] for r in records)
    phull = sum(r['part_hull'] for r in records)
    return dict(
        U=U, glob=glob, near=near,
        dual_pct=100.0 * dual_tx / n_slots, dual_tx=dual_tx, dual_rx=dual_rx,
        priv_pct=priv_pct, p50=p50, p95=p95,
        n_req=n_req, by_slot=by_slot, car_all=car_all, absent=absent,
        unsched=unsched, lost=lost, part_box=pbox, part_hull=phull,
    )


def paired_ci(orig_recs, bf_recs, fn):
    scenes = sorted({r['scene'] for r in orig_recs})
    o_by = collections.defaultdict(list)
    b_by = collections.defaultdict(list)
    for r in orig_recs:
        o_by[r['scene']].append(r)
    for r in bf_recs:
        b_by[r['scene']].append(r)
    diffs = np.array([fn(b_by[sc]) - fn(o_by[sc]) for sc in scenes])
    m = diffs.mean()
    hw = student.ppf(0.975, len(scenes) - 1) * diffs.std(ddof=1) / np.sqrt(len(scenes))
    return float(m), float(m - hw), float(m + hw), int((diffs > 1e-12).sum()), int((diffs < -1e-12).sum())


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    info = read(frozen / 'manifest.json')
    for name, sha in info['inputs'].items():
        assert digest(a.ar.ROOT / name) == sha

    jobs = [
        ('Common', 'Common', None, -1, 1, 0),
        ('RSMA', 'RSMA', None, -1, 1, 0),
        ('heur95_K5r', 'heur95', None, -1, 5, 1),
    ]
    for kind, i, path in paths():
        if kind == 'bc':
            net = network(path)
            jobs.append(('bc_K5r', kind, net, i, 5, 1))
        elif kind == 'pair_v2':
            net = network(path)
            jobs.append(('pair_v2_K2r', kind, net, i, 2, 1))
            jobs.append(('pair_v2_K5r', kind, net, i, 5, 1))

    model, gs = dev()
    assert len(gs) == 105
    results = collections.defaultdict(lambda: {'orig': [], 'boxfirst': []})
    rng = np.random.default_rng(2026)
    warm = set()

    for n, ix in enumerate(rng.permutation(len(gs))):
        g = gs[ix]
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        if len(g) not in warm:
            for job in jobs:
                trace_episode(g, slots, model, job, req, 'orig')
                trace_episode(g, slots, model, job, req, 'boxfirst')
            warm.add(len(g))
        for j in rng.permutation(len(jobs)):
            job = jobs[j]
            label = job[0]
            for arm in rng.permutation(['orig', 'boxfirst']):
                arm = str(arm)
                results[label][arm].append(trace_episode(g, slots, model, job, req, arm))
        if (n + 1) % 21 == 0:
            print(f'{n+1}/105 snapshots done', flush=True)

    # Sanity check orig matches dev6 report closely
    dev6_rows = read(frozen / 'rows.json')
    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        u_new = np.mean([r['U'] for r in results[label]['orig']])
        u_old = np.mean([r[5] for r in dev6_rows[label]])
        assert abs(u_new - u_old) < 1e-6, (label, u_new, u_old)

    save(OUT / 'records.json', dict(results))
    lines = []
    lines.append('=== ALL 105 DEV SNAPSHOTS (21 scenes x 5 frames, 0 holdout) ===')
    lines.append('method arm U*100 glob% near% dual% priv% p50/p95ms n_req s1% s2% s3% s5% carAll5% absent5% miss(un/lost/pBox/pHull)')
    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        for arm in ['orig', 'boxfirst']:
            s = summarize(results[label][arm])
            lines.append(
                f"{label:12s} {arm:8s} {s['U']:.4f} {s['glob']:.3f} {s['near']:.3f} "
                f"{s['dual_pct']:.2f} {s['priv_pct']:.2f} {s['p50']:.2f}/{s['p95']:.2f} "
                f"{s['n_req']} {s['by_slot'][0]:.2f} {s['by_slot'][1]:.2f} {s['by_slot'][2]:.2f} {s['by_slot'][4]:.2f} "
                f"{s['car_all']:.2f} {s['absent']:.2f} ({s['unsched']}/{s['lost']}/{s['part_box']}/{s['part_hull']})"
            )

    lines.append('\n=== PAIRED 21-SCENE 95% t-CIs: boxfirst - orig ===')
    def f_u(rs): return float(np.mean([r['U'] for r in rs]))
    def f_glob(rs): return float(np.mean([r['glob'] for r in rs]))
    def f_near(rs): return float(np.mean([r['near'] for r in rs]))
    def f_s1(rs): return 100.0 * sum(r['by_slot'][0] for r in rs) / max(sum(r['n_req'] for r in rs), 1)
    def f_s5(rs): return 100.0 * sum(r['by_slot'][4] for r in rs) / max(sum(r['n_req'] for r in rs), 1)
    def f_car5(rs): return 100.0 * sum(r['car_all'] for r in rs) / max(sum(r['n_cars_req'] for r in rs), 1)

    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        o_r, b_r = results[label]['orig'], results[label]['boxfirst']
        for name, fn in [('U', f_u), ('glob%', f_glob), ('near%', f_near), ('s1%', f_s1), ('s5%', f_s5), ('carAll5%', f_car5)]:
            m, lo, hi, w, l = paired_ci(o_r, b_r, fn)
            lines.append(f'{label:12s} {name:8s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}] W{w} L{l}')

    text = '\n'.join(lines)
    (OUT / 'report.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    lim, noise, power = single()
    with lim, noise, power:
        run()
