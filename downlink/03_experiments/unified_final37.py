"""Unified, strictly-frozen final verification on the 37 algorithm-holdout scenes (order[15:]).

IMPORTANT: These 37 scenes were previously viewed by holdout37_final.py.
This is a unified confirmatory run under ONE frozen configuration — NOT a fresh blind test:
  - Physical layer: microMix, 4 GHz/20 MHz, 2.261 mW/RB, 9 dB NF, err=0.02, SIC res=1e-4 (40 dB)
  - Candidate set : STRICTLY legacy8=False for ALL RSMA/Switch/Common/SDMA/OMA-TDMA & solvers
  - Predictor     : Frozen 3-output ExtraTrees for box(1)/hull(2); separate level-4 pred for Full-2D-zlib
  - Zero retraining, zero parameter tuning, zero edits to frozen main (solver-dev6-v1)

Outputs full per-snapshot/per-seed records for reproducibility:
  downlink/audit/unified_final37/{report.txt, summary.json, part_ab_records.json, part_c_records.json}

Run: python -u -B -m downlink.unified_final37
"""
import collections
import json
import time
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest, t as student_t, wilcoxon
from threadpoolctl import threadpool_limits

from .dev6 import D as frozen, a, dev, digest, network, paths, read, save, single
from .holdout37_supplement import fit_level4_predictor
from .joint_screen import load as snapshots
from .evaluate import codec
from .audit_motion import motion
from .qos_boxfirst import summarize
from .qos_lexico_dev import trace_arm_lex
from .qos_safety_override import scene_vals
from .qos_requests import requests
from .stage3_step1_fixed import score_std_and_near15
from .watch01 import TRAIN

OUT = a.OUT / 'unified_final37'


def paired_fmt(va, vb):
    d = np.array(vb, float) - np.array(va, float)
    n = len(d)
    m = float(d.mean())
    hw = float(student_t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    pos = int((d > 1e-12).sum())
    neg = int((d < -1e-12).sum())
    tie = int(n - pos - neg)
    p_sign = float(binomtest(pos, pos + neg, 0.5).pvalue) if (pos + neg) > 0 else 1.0
    try:
        p_wilc = float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue) if (pos + neg) > 0 else 1.0
    except Exception:
        p_wilc = float('nan')
    return f"{m:+.4f} [{m-hw:+.4f}, {m+hw:+.4f}] W/T/L={pos}/{tie}/{neg} sign_p={p_sign:.4f} wilc_p={p_wilc:.4f}"


def load_unified_holdout37():
    plan = read(a.OUT / 'watch04/plan.json')
    ids = list(plan['order'][15:])
    assert len(ids) == 37 and len(set(ids)) == 37
    assert not (set(ids) & (set(TRAIN) | set(plan['order'][:15])))

    model_frozen, dev_gs = dev()
    assert not (set(ids) & {g[0]['sc'] for g in dev_gs})
    model_4out = fit_level4_predictor()

    raw = snapshots([('train', i) for i in ids], codec)
    gs = [
        [s for s in raw if s['sc'] == i and s['fr'] == t]
        for i in ids
        for t in (10, 30, 50, 70, 90)
    ]
    assert len(gs) == 37 * 5 and all(1 <= len(g) <= 5 for g in gs)

    meta = motion(gs)
    for g in gs:
        for s in g:
            for k, o in s['o'].items():
                o['motion'] = meta[f"{s['sc']}/{s['fr']}/{s['car']}/{k}"]
                if o['motion'][1] is None:
                    o['motion'][1] = [0., 0.]
    return model_frozen, model_4out, gs, ids


def set_semantics(g, model_frozen, model_4out, include_lvl4=False):
    obs = [o for s in g for o in s['o'].values()]
    X = np.array([o['f'][:6] for o in obs], dtype=np.float32)
    dv = np.array([o['motion'] for o in obs])
    d, v = dv[:, 0], dv[:, 1]
    t_cpa = np.clip(-(d * v).sum(1) / np.maximum((v * v).sum(1), 1e-9), 0, 2)
    rel = np.maximum(0.0, 1.0 - np.linalg.norm(d + t_cpa[:, None] * v, axis=1) / 30.0)
    pf = model_frozen.predict(X)
    if include_lvl4:
        p4 = model_4out.predict(X)
        max_b = float(np.abs(p4[:, 1] - pf[:, 1]).max())
        max_h = float(np.abs(p4[:, 2] - pf[:, 2]).max())
        for o, yf, y4, r in zip(obs, pf, p4, rel):
            # Keep exact frozen box(1)/hull(2) predictions; attach level-4 full point pred only
            o['base'] = {0: 0.0, 1: float(yf[1]), 2: float(yf[2]), 4: float(y4[3])}
            o['rel'] = float(r)
        return max_b, max_h
    for o, yf, r in zip(obs, pf, rel):
        o['base'] = yf
        o['rel'] = float(r)
    return 0.0, 0.0


def run_ab_snapshot(g, slots):
    ma_specs = [
        ('OMA-TDMA', 'OMA'),
        ('SDMA', 'P'),
        ('NOMA-2U', 'N'),
        ('Common', 'C'),
        ('Switch', 'CP'),
        ('RSMA', 'CPM'),
    ]
    sem_specs = [
        ('Full-2D-zlib', (4,), 'full'),
        ('Box-Only', (1,), 'box'),
        ('Hull-Only', (2,), 'hull'),
        ('Dist-Only', (1, 2), 'dist'),
        ('NoFB-NoRel', (1, 2), 'nofb_norel'),
        ('NoFB-Rel', (1, 2), 'nofb_rel'),
    ]
    ma_keys = [t for t, _ in ma_specs]
    sem_keys = [t for t, _, _ in sem_specs]
    st_ma = {t: a.empty(g) for t in ma_keys}
    led_ma = {t: {} for t in ma_keys}
    std_ma = {t: [] for t in ma_keys}
    n15_ma = {t: [] for t in ma_keys}
    stat_ma = {t: collections.Counter() for t in ma_keys}

    st_sem = {t: a.empty(g) for t in sem_keys}
    led_sem = {t: {} for t in sem_keys}
    std_sem = {t: [] for t in sem_keys}
    n15_sem = {t: [] for t in sem_keys}
    stat_sem = {t: collections.Counter() for t in sem_keys}

    for t, (H, G, post) in enumerate(slots):
        # Strictly frozen candidate set: legacy8=False
        cs_cpm, ws_cpm = a.fast(g, H, post, t, 'CPM', legacy8=False)
        cs_noma, ws_noma = a.fast(g, H, post, t, 'N')

        for tag, pol in ma_specs:
            if pol == 'N':
                act = a.select(g, st_ma[tag], 'N', cs_noma)
                w = ws_noma[act[2]] if act else None
                st_ma[tag], led_ma[tag], r = a.apply(st_ma[tag], led_ma[tag], act, 'N', w, G, t)
            else:
                act = a.ref.select_rsma_action(g, st_ma[tag], cs_cpm, pol, (1, 2), 'nofb_rel')
                w = ws_cpm[act[2]] if act else None
                st_ma[tag], led_ma[tag], r = a.apply(st_ma[tag], led_ma[tag], act, pol, w, G, t)
            stat_ma[tag].update(r)
            vals = [score_std_and_near15(s, dd) for s, dd in zip(g, st_ma[tag][0])]
            std_ma[tag].append([v[0] for v in vals])
            nv = [v[1] for v in vals if v[1] is not None]
            n15_ma[tag].append(float(np.mean(nv)) if nv else None)

        for tag, levels, sem_mode in sem_specs:
            act = a.ref.select_rsma_action(g, st_sem[tag], cs_cpm, 'CPM', levels, sem_mode)
            w = ws_cpm[act[2]] if act else None
            st_sem[tag], led_sem[tag], r = a.apply(st_sem[tag], led_sem[tag], act, 'CPM', w, G, t)
            stat_sem[tag].update(r)
            vals = [score_std_and_near15(s, dd) for s, dd in zip(g, st_sem[tag][0])]
            std_sem[tag].append([v[0] for v in vals])
            nv = [v[1] for v in vals if v[1] is not None]
            n15_sem[tag].append(float(np.mean(nv)) if nv else None)

    out = {'sc': int(g[0]['sc']), 'fr': int(g[0]['fr']), 'MA': {}, 'SEM': {}}
    for tag in ma_keys:
        arr = np.array(std_ma[tag])
        nv = [x for x in n15_ma[tag] if x is not None]
        out['MA'][tag] = dict(
            slot_mean=arr.mean(1).tolist(),
            overall=float(arr.mean()),
            near15_mean=float(np.mean(nv)) if nv else None,
            car_mean=arr.mean(0).tolist(),
            stats=dict(stat_ma[tag]),
        )
    for tag in sem_keys:
        arr = np.array(std_sem[tag])
        nv = [x for x in n15_sem[tag] if x is not None]
        out['SEM'][tag] = dict(
            slot_mean=arr.mean(1).tolist(),
            overall=float(arr.mean()),
            near15_mean=float(np.mean(nv)) if nv else None,
            car_mean=arr.mean(0).tolist(),
            stats=dict(stat_sem[tag]),
        )
    return out


def run():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'report.txt').exists(), 'unified_final37 already exists'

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

    print("Loading 37 holdout scenes (unified strictly-frozen legacy8=False) ...", flush=True)
    model_frozen, model_4out, gs, ids = load_unified_holdout37()
    print(f"Loaded {len(gs)} snapshots / {len(ids)} scenes ({time.perf_counter() - t0:.1f}s)", flush=True)

    ab_records = []
    max_b_all = max_h_all = 0.0
    arms_c = ['orig', 'lexico_s5']
    c_results = collections.defaultdict(lambda: {arm: [] for arm in arms_c})
    ms_by_n = collections.defaultdict(lambda: collections.defaultdict(list))
    rng = np.random.default_rng(2032)
    warm = set()

    for n, ix in enumerate(rng.permutation(len(gs))):
        g = gs[ix]
        slots = a.slots(g)
        # Preserve full-length o['c'] (incl. level 4 zlib) before Part C's a.encode mutates it
        saved_c = [(o, list(o['c'])) for s in g for o in s['o'].values()]

        # Part C FIRST (exact frozen 3-output numpy array semantics for requests(g) & solvers)
        set_semantics(g, model_frozen, model_4out, include_lvl4=False)
        req, _ = requests(g)
        if len(g) not in warm:
            for job in jobs:
                trace_arm_lex(g, slots, model_frozen, job, req, 'orig')
                trace_arm_lex(g, slots, model_frozen, job, req, 'lexico_s5')
            warm.add(len(g))
        for j in rng.permutation(len(jobs)):
            job = jobs[j]
            label = job[0]
            for arm in rng.permutation(arms_c):
                rec = trace_arm_lex(g, slots, model_frozen, job, req, str(arm))
                c_results[label][str(arm)].append(rec)
                if str(arm) == 'orig':
                    ms_by_n[label][len(g)].extend(rec['act_ms'])

        # Restore full o['c'] and run Part A & B (exact frozen box/hull + separate level-4 pred, legacy8=False)
        for o, c_vals in saved_c:
            o['c'] = c_vals
        mb, mh = set_semantics(g, model_frozen, model_4out, include_lvl4=True)
        max_b_all = max(max_b_all, mb)
        max_h_all = max(max_h_all, mh)
        ab_records.append(run_ab_snapshot(g, slots))

        if (n + 1) % 37 == 0 or (n + 1) == len(gs):
            print(f"  progress {n+1}/{len(gs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Sort AB records deterministically by (sc, fr)
    ab_records.sort(key=lambda r: (r['sc'], r['fr']))

    lines = [
        f"=== UNIFIED STRICTLY-FROZEN VERIFICATION ON 37 SCENES (order[15:], {len(gs)} snaps, legacy8=False) ===",
        "NOTE: Previously-viewed 37 scenes — unified confirmatory verification, NOT a fresh blind test.",
        f"Frozen box/hull vs 4-out max |diff| across all 37 scenes: box={max_b_all:.6f}, hull={max_h_all:.6f}",
        "Physical layer: microMix, 4 GHz/20 MHz, 2.261 mW/RB, 9 dB NF, err=0.02, SIC res=1e-4 (40 dB).",
    ]

    # --- PART A ---
    lines.append("\n=== PART A: Multiple-Access Baselines (Graded NoFB-Rel, legacy8=False, fair 2U-NOMA) ===")
    lines.append(f"{'policy':9s} | {'meanIoU':8s} | {'near15m':8s} | {'P10':5s} | {'sentC/P':10s} | {'effC/P':10s} | {'effC%':6s} | {'sm/df':7s} | {'outC/P':7s}")
    ma_tags = ['OMA-TDMA', 'SDMA', 'NOMA-2U', 'Common', 'Switch', 'RSMA']
    ma_sc, ma_n15_sc = {}, {}
    for tag in ma_tags:
        smat = np.array([r['MA'][tag]['slot_mean'] for r in ab_records]) * 100
        nvals = [r['MA'][tag]['near15_mean'] * 100 for r in ab_records if r['MA'][tag]['near15_mean'] is not None]
        car_all = np.concatenate([np.array(r['MA'][tag]['car_mean']) for r in ab_records]) * 100
        def avg(k): return float(np.mean([r['MA'][tag]['stats'].get(k, 0) for r in ab_records]))
        eff_c, eff_p = avg('eff_c'), avg('eff_p')
        eff_pct = 100.0 * eff_c / max(1.0, eff_c + eff_p)
        cs = sum(r['MA'][tag]['stats'].get('cross_same', 0) for r in ab_records)
        cd = sum(r['MA'][tag]['stats'].get('cross_diff', 0) for r in ab_records)
        oc = sum(r['MA'][tag]['stats'].get('out_c', 0) for r in ab_records)
        op = sum(r['MA'][tag]['stats'].get('out_p', 0) for r in ab_records)
        lines.append(
            f"{tag:9s} | {smat.mean():7.3f}% | {np.mean(nvals):7.3f}% | {np.percentile(car_all, 10):5.2f} | "
            f"{avg('sent_c'):4.0f}/{avg('sent_p'):<5.0f} | {eff_c:4.0f}/{eff_p:<5.0f} | "
            f"{eff_pct:5.1f}% | {cs:3d}/{cd:<3d} | {oc:3d}/{op:<3d}"
        )
        ma_sc[tag] = [np.mean([r['MA'][tag]['overall'] * 100 for r in ab_records if r['sc'] == sc]) for sc in ids]
        ma_n15_sc[tag] = [np.mean([r['MA'][tag]['near15_mean'] * 100 for r in ab_records if r['sc'] == sc and r['MA'][tag]['near15_mean'] is not None]) for sc in ids]

    lines.append("\n  Paired 37-scene diffs (RSMA - baseline):")
    for ref in ['OMA-TDMA', 'SDMA', 'NOMA-2U', 'Common', 'Switch']:
        lines.append(f"    RSMA - {ref:8s} (meanIoU): " + paired_fmt(ma_sc[ref], ma_sc['RSMA']))
        if ref in ('Common', 'Switch'):
            lines.append(f"    RSMA - {ref:8s} (near15m): " + paired_fmt(ma_n15_sc[ref], ma_n15_sc['RSMA']))

    # --- PART B ---
    lines.append("\n=== PART B: Semantic Ablations under frozen RSMA (legacy8=False) ===")
    lines.append(f"{'variant':12s} | {'meanIoU':8s} | {'near15m':8s} | {'s1':5s} {'s5':5s} | {'sent/sn':7s} | {'eff/sn':7s} | {'box/hull':9s}")
    sem_tags = ['Full-2D-zlib', 'Box-Only', 'Hull-Only', 'Dist-Only', 'NoFB-NoRel', 'NoFB-Rel']
    sem_sc, sem_n15_sc = {}, {}
    for tag in sem_tags:
        smat = np.array([r['SEM'][tag]['slot_mean'] for r in ab_records]) * 100
        nvals = [r['SEM'][tag]['near15_mean'] * 100 for r in ab_records if r['SEM'][tag]['near15_mean'] is not None]
        sent = np.mean([r['SEM'][tag]['stats'].get('sent_c', 0) + r['SEM'][tag]['stats'].get('sent_p', 0) for r in ab_records])
        eff = np.mean([r['SEM'][tag]['stats'].get('eff_c', 0) + r['SEM'][tag]['stats'].get('eff_p', 0) for r in ab_records])
        bd = sum(r['SEM'][tag]['stats'].get('box_done', 0) for r in ab_records)
        hd = sum(r['SEM'][tag]['stats'].get('hull_done', 0) for r in ab_records)
        lines.append(
            f"{tag:12s} | {smat.mean():7.3f}% | {np.mean(nvals):7.3f}% | {smat[:,0].mean():5.2f} {smat[:,4].mean():5.2f} | "
            f"{sent:7.0f} | {eff:7.0f} | {bd:4d}/{hd:<4d}"
        )
        sem_sc[tag] = [np.mean([r['SEM'][tag]['overall'] * 100 for r in ab_records if r['sc'] == sc]) for sc in ids]
        sem_n15_sc[tag] = [np.mean([r['SEM'][tag]['near15_mean'] * 100 for r in ab_records if r['sc'] == sc and r['SEM'][tag]['near15_mean'] is not None]) for sc in ids]

    lines.append("\n  Paired 37-scene diffs (NoFB-Rel - variant):")
    for ref in ['Full-2D-zlib', 'Box-Only', 'Hull-Only', 'Dist-Only', 'NoFB-NoRel']:
        lines.append(f"    NoFB-Rel - {ref:12s} (meanIoU): " + paired_fmt(sem_sc[ref], sem_sc['NoFB-Rel']))
        lines.append(f"    NoFB-Rel - {ref:12s} (near15m): " + paired_fmt(sem_n15_sc[ref], sem_n15_sc['NoFB-Rel']))

    # --- PART C ---
    def f_u(rs): return float(np.mean([r['U'] for r in rs]))
    def f_g(rs): return float(np.mean([r['glob'] for r in rs]))
    def f_n(rs): return float(np.mean([r['near'] for r in rs]))
    def f_s5(rs): return 100.0 * sum(r['by_slot'][4] for r in rs) / max(sum(r['n_req'] for r in rs), 1)
    def f_c5(rs): return 100.0 * sum(r['car_all'] for r in rs) / max(sum(r['n_cars_req'] for r in rs), 1)

    labels = ['Common', 'RSMA', 'heur95_K5r', 'bc_K5r', 'pair_v2_K2r', 'pair_v2_K5r']
    lines.append("\n=== PART C: Solvers & Level-2 Lexicographic QoS (orig vs lexico_s5, legacy8=False, 6 seeds) ===")
    lines.append("method       arm        U*100  glob%  near%  dual%  priv%  p50/p95ms    DW_s5% SE_s5% DW_car5% SE_car5% absent5% miss(un/lost/pBox/pHull)")
    for label in labels:
        for arm in arms_c:
            rs = c_results[label][arm]
            s = summarize(rs)
            _, s5_arr = scene_vals(rs, f_s5)
            _, c5_arr = scene_vals(rs, f_c5)
            lines.append(
                f"{label:12s} {arm:10s} {s['U']:.4f} {s['glob']:.3f} {s['near']:.3f} "
                f"{s['dual_pct']:.2f} {s['priv_pct']:.2f} {s['p50']:.2f}/{s['p95']:.2f} "
                f"{s['by_slot'][4]:.2f} {s5_arr.mean():.2f} {s['car_all']:.2f} {c5_arr.mean():.2f} "
                f"{s['absent']:.2f} ({s['unsched']}/{s['lost']}/{s['part_box']}/{s['part_hull']})"
            )

    lines.append("\n=== LATENCY BY VEHICLE COUNT (orig, active ms P50/P95) ===")
    for label in labels:
        parts = []
        for nc in sorted(ms_by_n[label]):
            arr = ms_by_n[label][nc]
            if arr:
                p50, p95 = np.percentile(arr, [50, 95])
                parts.append(f"{nc}c:{p50:.2f}/{p95:.2f}(n={len(arr)})")
        lines.append(f"  {label:12s} " + "  ".join(parts))

    lines.append("\n=== PAIRED 37-SCENE SOLVER COMPARISONS (orig) ===")
    for other in ['Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K2r']:
        _, va = scene_vals(c_results[other]['orig'], f_u)
        _, vb = scene_vals(c_results['pair_v2_K5r']['orig'], f_u)
        lines.append(f"  pair_v2_K5r - {other:11s} (U): " + paired_fmt(va, vb))

    lines.append("\n=== PAIRED 37-SCENE QOS TESTS (lexico_s5 - orig) ===")
    for label in labels:
        lines.append(f"[{label}]")
        for nm, fn in [('U', f_u), ('glob%', f_g), ('near%', f_n), ('s5%', f_s5), ('car5%', f_c5)]:
            _, va = scene_vals(c_results[label]['orig'], fn)
            _, vb = scene_vals(c_results[label]['lexico_s5'], fn)
            lines.append(f"  {nm:6s} " + paired_fmt(va, vb))

    lines.append("\n=== PER-SEED SUMMARY: pair_v2_K5r (orig / lexico_s5) ===")
    for sd in range(6):
        r0 = summarize([r for r in c_results['pair_v2_K5r']['orig'] if r['seed'] == sd])
        r1 = summarize([r for r in c_results['pair_v2_K5r']['lexico_s5'] if r['seed'] == sd])
        lines.append(
            f"  seed{sd}: orig U={r0['U']:.4f} dual={r0['dual_pct']:.2f}% s5={r0['by_slot'][4]:.2f}% | "
            f"lex U={r1['U']:.4f} dual={r1['dual_pct']:.2f}% s5={r1['by_slot'][4]:.2f}% miss=({r1['unsched']}/{r1['lost']}/{r1['part_box']}/{r1['part_hull']})"
        )

    txt = "\n".join(lines)
    (OUT / 'report.txt').write_text(txt, encoding='utf-8')
    save(OUT / 'part_ab_records.json', ab_records)
    save(OUT / 'part_c_records.json', {label: {arm: c_results[label][arm] for arm in arms_c} for label in labels})
    save(OUT / 'summary.json', {
        'ids': ids,
        'n_snapshots': len(gs),
        'max_box_diff_4out_vs_frozen': max_b_all,
        'max_hull_diff_4out_vs_frozen': max_h_all,
        'part_c_summary': {label: {arm: summarize(c_results[label][arm]) for arm in arms_c} for label in labels},
    })
    print("\n" + txt, flush=True)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        run()
