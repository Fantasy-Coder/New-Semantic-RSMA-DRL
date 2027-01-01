"""Single-shot frozen verification on the 37 remaining sealed algorithm-holdout scenes.

Zero retraining, zero parameter tuning, zero edits to frozen files.
Evaluates: Common, RSMA, heur95_K5r, bc_K5r (6), pair_v2_K2r (6), pair_v2_K5r (6)
under both `orig` (main solver-dev6-v1) and `slack1_override` (explore/urllc-qos).

Run: python -B -m downlink.holdout37_final
"""
import collections
import numpy as np
from scipy.stats import t as student, binomtest, wilcoxon
from .dev6 import D as frozen, a, network, paths, single, digest, dev, read, save
from .watch01 import TRAIN
from .joint_screen import load as snapshots
from .evaluate import codec
from .audit_motion import motion
from .qos_requests import requests
from .qos_boxfirst import summarize
from .qos_safety_override import trace_arm, scene_vals

OUT = a.OUT / 'holdout37'


def load_holdout37():
    plan = read(a.OUT / 'watch04/plan.json')
    ids = list(plan['order'][15:])
    assert len(ids) == 37 and len(set(ids)) == 37
    used_prev = set(TRAIN) | set(plan['order'][:15])
    assert not (set(ids) & used_prev)
    model, dev_gs = dev()
    dev_ids = {g[0]['sc'] for g in dev_gs}
    assert not (set(ids) & dev_ids)

    raw = snapshots([('train', i) for i in ids], codec)
    gs = [[s for s in raw if s['sc'] == i and s['fr'] == t] for i in ids for t in (10, 30, 50, 70, 90)]
    assert len(gs) == 37 * 5 and all(1 <= len(g) <= 5 for g in gs)
    meta = motion(gs)
    for g in gs:
        for s in g:
            for k, o in s['o'].items():
                o['motion'] = meta[f"{s['sc']}/{s['fr']}/{s['car']}/{k}"]
                if o['motion'][1] is None:
                    o['motion'][1] = [0., 0.]
    return model, gs, ids


def paired_report(name, a_recs, b_recs, fn):
    _, va = scene_vals(a_recs, fn)
    _, vb = scene_vals(b_recs, fn)
    d = vb - va
    n = len(d)
    m = float(d.mean())
    hw = float(student.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    pos = int((d > 1e-12).sum())
    neg = int((d < -1e-12).sum())
    tie = int(n - pos - neg)
    p_sign = float(binomtest(pos, pos + neg, 0.5).pvalue) if (pos + neg) > 0 else 1.0
    try:
        p_wilc = float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue) if (pos + neg) > 0 else 1.0
    except Exception:
        p_wilc = float('nan')
    return f"{name:28s} {m:+.4f} [{m-hw:+.4f},{m+hw:+.4f}] W/T/L={pos}/{tie}/{neg} sign_p={p_sign:.4f} wilc_p={p_wilc:.4f}"


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'report.txt').exists(), 'holdout37 already completed — do not rerun/tune!'

    info = read(frozen / 'manifest.json')
    for name, sha in info['inputs'].items():
        assert digest(a.ar.ROOT / name) == sha

    jobs = [
        ('Common', 'Common', None, -1, 1, 0),
        ('RSMA', 'RSMA', None, -1, 1, 0),
        ('heur95_K5r', 'heur95', None, -1, 5, 1),
    ]
    for kind, i, path in paths():
        rel = path.relative_to(a.OUT).as_posix()
        assert digest(path) == info['weights'][rel], ('weight hash mismatch', rel)
        net = network(path)
        if kind == 'bc':
            jobs.append(('bc_K5r', kind, net, i, 5, 1))
        elif kind == 'pair_v2':
            jobs.append(('pair_v2_K2r', kind, net, i, 2, 1))
            jobs.append(('pair_v2_K5r', kind, net, i, 5, 1))

    model, gs, ids = load_holdout37()
    arms = ['orig', 'slack1_override']
    results = collections.defaultdict(lambda: {arm: [] for arm in arms})
    # Also track per-car-count active ms for orig
    ms_by_n = collections.defaultdict(lambda: collections.defaultdict(list))
    rng = np.random.default_rng(2029)
    warm = set()

    for n, ix in enumerate(rng.permutation(len(gs))):
        g = gs[ix]
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        if len(g) not in warm:
            for job in jobs:
                trace_arm(g, slots, model, job, req, 'orig')
                trace_arm(g, slots, model, job, req, 'slack1_override')
            warm.add(len(g))
        for j in rng.permutation(len(jobs)):
            job = jobs[j]
            label = job[0]
            for arm in rng.permutation(arms):
                rec = trace_arm(g, slots, model, job, req, str(arm))
                results[label][str(arm)].append(rec)
                if str(arm) == 'orig':
                    ms_by_n[label][len(g)].extend(rec['act_ms'])
        if (n + 1) % 37 == 0:
            print(f'{n+1}/{len(gs)} holdout snapshots done', flush=True)

    def f_u(rs): return float(np.mean([r['U'] for r in rs]))
    def f_g(rs): return float(np.mean([r['glob'] for r in rs]))
    def f_n(rs): return float(np.mean([r['near'] for r in rs]))
    def f_s5(rs): return 100.0 * sum(r['by_slot'][4] for r in rs) / max(sum(r['n_req'] for r in rs), 1)
    def f_c5(rs): return 100.0 * sum(r['car_all'] for r in rs) / max(sum(r['n_cars_req'] for r in rs), 1)

    labels = ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']
    lines = [f'=== HOLDOUT 37 SCENES ({len(gs)} snapshots, 6 seeds for learned, 0 retraining) ===']
    lines.append('method       arm              U*100  glob%  near%  dual%  priv%  p50/p95ms    DW_s5% SE_s5% DW_car5% SE_car5% absent5% miss(un/lost/pBox/pHull)')
    for label in labels:
        for arm in arms:
            rs = results[label][arm]
            s = summarize(rs)
            _, s5_arr = scene_vals(rs, f_s5)
            _, c5_arr = scene_vals(rs, f_c5)
            lines.append(
                f"{label:12s} {arm:16s} {s['U']:.4f} {s['glob']:.3f} {s['near']:.3f} "
                f"{s['dual_pct']:.2f} {s['priv_pct']:.2f} {s['p50']:.2f}/{s['p95']:.2f} "
                f"{s['by_slot'][4]:.2f} {s5_arr.mean():.2f} {s['car_all']:.2f} {c5_arr.mean():.2f} "
                f"{s['absent']:.2f} ({s['unsched']}/{s['lost']}/{s['part_box']}/{s['part_hull']})"
            )

    lines.append('\n=== LATENCY BY VEHICLE COUNT (orig, active ms P50/P95) ===')
    for label in labels:
        parts = []
        for nc in sorted(ms_by_n[label]):
            arr = ms_by_n[label][nc]
            if arr:
                p50, p95 = np.percentile(arr, [50, 95])
                parts.append(f'{nc}c:{p50:.2f}/{p95:.2f}(n={len(arr)})')
        lines.append(f'  {label:12s} ' + '  '.join(parts))

    lines.append('\n=== PAIRED 37-SCENE TESTS: PRIMARY SOLVER COMPARISONS (orig) ===')
    for other in ['Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K2r']:
        lines.append(paired_report(f'pair_v2_K5r-{other} (U)', results[other]['orig'], results['pair_v2_K5r']['orig'], f_u))
    for other in ['Common', 'heur95_K5r', 'RSMA']:
        lines.append(paired_report(f'bc_K5r-{other} (U)', results[other]['orig'], results['bc_K5r']['orig'], f_u))

    lines.append('\n=== PAIRED 37-SCENE TESTS: slack1_override - orig ===')
    for label in labels:
        lines.append(f'[{label}]')
        for nm, fn in [('U', f_u), ('glob%', f_g), ('near%', f_n), ('s5%', f_s5), ('car5%', f_c5)]:
            lines.append('  ' + paired_report(nm, results[label]['orig'], results[label]['slack1_override'], fn))

    # Per-seed sanity on pair_v2_K5r orig
    lines.append('\n=== PER-SEED SUMMARY: pair_v2_K5r (orig) ===')
    for sd in range(6):
        rs = [r for r in results['pair_v2_K5r']['orig'] if r['seed'] == sd]
        s = summarize(rs)
        lines.append(f"  seed{sd}: U={s['U']:.4f} glob={s['glob']:.3f}% near={s['near']:.3f}% dual={s['dual_pct']:.2f}% priv={s['priv_pct']:.2f}% s5={s['by_slot'][4]:.2f}%")

    text = '\n'.join(lines)
    (OUT / 'report.txt').write_text(text, encoding='utf-8')
    save(OUT / 'summary.json', {
        'ids': ids,
        'n_snapshots': len(gs),
        'summary': {label: {arm: summarize(results[label][arm]) for arm in arms} for label in labels},
    })
    print(text)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        run()
