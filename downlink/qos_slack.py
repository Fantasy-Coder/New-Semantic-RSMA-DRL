"""Literature-guided deadline-slack safety fallback vs orig & hard boxfirst.

Motivated by SB-DAS / EDF safety fallback (arXiv:2608.30206v1, MDPI 2026):
run nominal utility-maximizing packing while deadline slack is ample, and
activate deterministic critical-box-first fallback only in the final 1 or 2 slots.

All 105 dev snapshots, 0 holdout, zero retraining, zero edits to frozen files.
Run: python -B -m downlink.qos_slack
"""
from unittest.mock import patch
import collections
import numpy as np
from scipy.stats import t as student
from .dev6 import D as frozen, a, episode, network, paths, single, digest, dev, read, save
from .qos_screen import requests
from .qos_boxfirst import make_boxfirst_builder, summarize, paired_ci

OUT = a.OUT / 'qos_slack'


def trace_arm(g, slots, model, job, req, trigger_t):
    """trigger_t: None -> orig, 0 -> boxfirst (all slots), 3 -> slack2 (slots 4-5), 4 -> slack1 (slot 5 only)."""
    label, kind, net, seed, K, refine_flag = job
    crit_set = {(r['car'], r['obj']) for r in req}
    seen = [dict(attempt=[], rx=[], first=None, level=None) for _ in req]
    idx = {(r['car'], r['obj']): i for i, r in enumerate(req)}
    orig_apply = a.apply
    orig_builder = a.ref.build_orders_v2
    bf_builder = make_boxfirst_builder(orig_builder, crit_set)
    cur_t = [-1]

    def dyn_builder(group, done, parts, levels, sem_mode):
        if trigger_t is not None and cur_t[0] >= trigger_t:
            return bf_builder(group, done, parts, levels, sem_mode)
        return orig_builder(group, done, parts, levels, sem_mode)

    def observe(st, ledger, act, pol, w, G, t):
        after = orig_apply(st, ledger, act, pol, w, G, t)
        cur_t[0] = t + 1  # prepare next slot (after t executes)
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
                rec_lvl = after[0][0][u][k]
                seen[i].update(first=t + 1, level=rec_lvl)
        return after

    # Set slot-0 trigger before episode starts
    cur_t[0] = 0
    if trigger_t is None:
        with patch.object(a, 'apply', observe):
            rows = episode(g, slots, model, kind, net, seed, K, refine_flag)
    else:
        with patch.object(a, 'apply', observe), patch.object(a.ref, 'build_orders_v2', dyn_builder):
            rows = episode(g, slots, model, kind, net, seed, K, refine_flag)

    n_req = len(req)
    by_slot = [0] * 5
    cars_with_req = {}
    absent_tot = absent_done = 0
    unsched = lost = part_box = part_hull = 0
    miss_low_cap = 0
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
                if rec['rx'][-1][1] == 1:
                    part_box += 1
                else:
                    part_hull += 1
            elif rec['attempt']:
                lost += 1
            else:
                unsched += 1
                # Check if vehicle u received zero bits across all 5 slots (rough proxy check not needed here; tracked in report)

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


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    info = read(frozen / 'manifest.json')
    for name, sha in info['inputs'].items():
        assert digest(a.ar.ROOT / name) == sha

    # Focus on core comparison methods: Common, RSMA, heur95_K5r, bc_K5r (6), pair_v2_K2r (6), pair_v2_K5r (6)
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
    arms = [('orig', None), ('slack1', 4), ('slack2', 3), ('boxfirst', 0)]
    results = collections.defaultdict(lambda: {name: [] for name, _ in arms})
    rng = np.random.default_rng(2027)

    for n, ix in enumerate(rng.permutation(len(gs))):
        g = gs[ix]
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        for j in rng.permutation(len(jobs)):
            job = jobs[j]
            label = job[0]
            for arm_idx in rng.permutation(len(arms)):
                arm_name, trig = arms[int(arm_idx)]
                results[label][arm_name].append(trace_arm(g, slots, model, job, req, trig))
        if (n + 1) % 21 == 0:
            print(f'{n+1}/105 snapshots done', flush=True)

    # Sanity check against dev6 frozen rows
    dev6_rows = read(frozen / 'rows.json')
    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        u_new = np.mean([r['U'] for r in results[label]['orig']])
        u_old = np.mean([r[5] for r in dev6_rows[label]])
        assert abs(u_new - u_old) < 1e-6, (label, u_new, u_old)

    lines = []
    lines.append('=== DEADLINE-SLACK SAFETY FALLBACK (ALL 105 DEV SNAPSHOTS, 0 HOLDOUT) ===')
    lines.append('method       arm      U*100  glob%  near%  dual%  priv%  s1%   s3%   s5%   carAll5% absent5% miss(un/lost/pBox/pHull)')
    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        for arm_name, _ in arms:
            s = summarize(results[label][arm_name])
            lines.append(
                f"{label:12s} {arm_name:8s} {s['U']:.4f} {s['glob']:.3f} {s['near']:.3f} "
                f"{s['dual_pct']:.2f} {s['priv_pct']:.2f} "
                f"{s['by_slot'][0]:.2f} {s['by_slot'][2]:.2f} {s['by_slot'][4]:.2f} "
                f"{s['car_all']:.2f} {s['absent']:.2f} ({s['unsched']}/{s['lost']}/{s['part_box']}/{s['part_hull']})"
            )

    lines.append('\n=== PAIRED 21-SCENE 95% t-CIs vs orig (pair_v2_K5r & RSMA & Common) ===')
    def f_u(rs): return float(np.mean([r['U'] for r in rs]))
    def f_glob(rs): return float(np.mean([r['glob'] for r in rs]))
    def f_near(rs): return float(np.mean([r['near'] for r in rs]))
    def f_s5(rs): return 100.0 * sum(r['by_slot'][4] for r in rs) / max(sum(r['n_req'] for r in rs), 1)
    def f_car5(rs): return 100.0 * sum(r['car_all'] for r in rs) / max(sum(r['n_cars_req'] for r in rs), 1)

    for label in ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']:
        for arm_name in ['slack1', 'slack2', 'boxfirst']:
            o_r, b_r = results[label]['orig'], results[label][arm_name]
            u_m, u_lo, u_hi, _, _ = paired_ci(o_r, b_r, f_u)
            g_m, g_lo, g_hi, _, _ = paired_ci(o_r, b_r, f_glob)
            s5_m, s5_lo, s5_hi, s5_w, s5_l = paired_ci(o_r, b_r, f_s5)
            c5_m, c5_lo, c5_hi, c5_w, c5_l = paired_ci(o_r, b_r, f_car5)
            lines.append(
                f"{label:12s} {arm_name:8s}-orig  U:{u_m:+.4f}[{u_lo:+.4f},{u_hi:+.4f}]  "
                f"glob:{g_m:+.3f}[{g_lo:+.3f},{g_hi:+.3f}]  "
                f"s5:{s5_m:+.2f}[{s5_lo:+.2f},{s5_hi:+.2f}]({s5_w}/{s5_l})  "
                f"car5:{c5_m:+.2f}[{c5_lo:+.2f},{c5_hi:+.2f}]({c5_w}/{c5_l})"
            )

    text = '\n'.join(lines)
    (OUT / 'report.txt').write_text(text, encoding='utf-8')
    save(OUT / 'summary.json', {
        label: {arm_name: summarize(results[label][arm_name]) for arm_name, _ in arms}
        for label in results
    })
    print(text)


if __name__ == '__main__':
    lim, noise, power = single()
    with lim, noise, power:
        run()
