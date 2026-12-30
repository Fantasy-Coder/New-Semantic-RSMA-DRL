"""Dev-only 2x2 decomposition of the version mismatch caught by GPT:
  Factor 1: Predictor  (`frozen` 3-output ExtraTrees vs `4out` ExtraTrees from holdout37_supplement)
  Factor 2: legacy8    (`False` frozen alpha_fair vs `True` stage3_step1_fixed / holdout37_supplement)

Strictly DEV ONLY (21 scenes, 105 snapshots). Zero holdout scenes touched.
Reports Common, Switch, RSMA (meanIoU, near15m) and paired 21-scene `RSMA - Switch`.

Run: python -u -B -m downlink.version_diff_dev
"""
import collections
import json
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest, t as student_t, wilcoxon
from threadpoolctl import threadpool_limits

from . import step2a as a
from .dev6 import dev, single
from .holdout37_supplement import fit_level4_predictor
from .stage3_step1_fixed import score_std_and_near15

OUT = a.OUT / 'version_diff_dev'


def eval_snapshot_config(g, slots, model_frozen, model_4out, pred_kind, legacy8):
    # Populate o['base'] and o['rel'] per predictor version
    obs = [o for s in g for o in s['o'].values()]
    X = np.array([o['f'][:6] for o in obs], dtype=np.float32)
    dv = np.array([o['motion'] for o in obs])
    d, v = dv[:, 0], dv[:, 1]
    t_cpa = np.clip(-(d * v).sum(1) / np.maximum((v * v).sum(1), 1e-9), 0, 2)
    rel = np.maximum(0.0, 1.0 - np.linalg.norm(d + t_cpa[:, None] * v, axis=1) / 30.0)
    if pred_kind == 'frozen':
        preds = model_frozen.predict(X)
        for o, y, r in zip(obs, preds, rel):
            o['base'] = {0: 0.0, 1: float(y[1]), 2: float(y[2])}
            o['rel'] = float(r)
    else:
        preds = model_4out.predict(X)
        for o, y, r in zip(obs, preds, rel):
            o['base'] = {0: 0.0, 1: float(y[1]), 2: float(y[2]), 4: float(y[3])}
            o['rel'] = float(r)

    out = {}
    for name, pol in [('Common', 'C'), ('Switch', 'CP'), ('RSMA', 'CPM')]:
        st = a.empty(g)
        led = {}
        ious, nears = [], []
        dual_tx = 0
        for t, (H, G, post) in enumerate(slots):
            cs, ws = a.fast(g, H, post, t, pol, legacy8=legacy8)
            act = a.select(g, st, pol, cs)
            w = ws[act[2]] if act else None
            st, led, r = a.apply(st, led, act, pol, w, G, t)
            if r.get('sent_c', 0) > 0 and r.get('sent_p', 0) > 0:
                dual_tx += 1
            vals = [score_std_and_near15(s, dd) for s, dd in zip(g, st[0])]
            ious.append(float(np.mean([u for u, _ in vals])))
            nv = [vv for _, vv in vals if vv is not None]
            if nv:
                nears.append(float(np.mean(nv)))
        out[name] = dict(
            sc=int(g[0]['sc']),
            fr=int(g[0]['fr']),
            mean=float(np.mean(ious)) * 100.0,
            near=float(np.mean(nears)) * 100.0 if nears else None,
            dual_tx=dual_tx,
        )
    return out


def paired_ci(va, vb):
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
    return f"{m:+.3f} pp [{m-hw:+.3f}, {m+hw:+.3f}] W/T/L={pos}/{tie}/{neg} sign_p={p_sign:.4f} wilc_p={p_wilc:.4f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model_frozen, gs = dev()
    model_4out = fit_level4_predictor()
    sc_ids = sorted({g[0]['sc'] for g in gs})
    assert len(gs) == 105 and len(sc_ids) == 21

    # Also measure max/mean |pred_4out - pred_frozen| on box/hull over all dev objects
    obs_all = [o for g in gs for s in g for o in s['o'].values()]
    X_all = np.array([o['f'][:6] for o in obs_all], dtype=np.float32)
    pf = model_frozen.predict(X_all)
    p4 = model_4out.predict(X_all)
    diff_box = np.abs(p4[:, 1] - pf[:, 1])
    diff_hull = np.abs(p4[:, 2] - pf[:, 2])

    configs = [
        ('frozen_L8off', 'frozen', False),
        ('frozen_L8on',  'frozen', True),
        ('4out_L8off',   '4out',   False),
        ('4out_L8on',    '4out',   True),
    ]
    res = {tag: collections.defaultdict(list) for tag, _, _ in configs}
    for i, g in enumerate(gs, 1):
        slots = a.slots(g)
        for tag, pk, l8 in configs:
            out = eval_snapshot_config(g, slots, model_frozen, model_4out, pk, l8)
            for pol in ('Common', 'Switch', 'RSMA'):
                res[tag][pol].append(out[pol])
        if i % 21 == 0:
            print(f"{i}/105 dev snapshots done", flush=True)

    lines = [
        "=== DEV 21-SCENE / 105-SNAPSHOT 2x2 VERSION DECOMPOSITION (0 holdout scenes touched) ===",
        f"Predictor diff |4out - frozen| across {len(obs_all)} dev objects:",
        f"  box (j=1):  mean={diff_box.mean():.6f}, max={diff_box.max():.6f}",
        f"  hull (j=2): mean={diff_hull.mean():.6f}, max={diff_hull.max():.6f}",
        "",
        "config        | Common (IoU/near) | Switch (IoU/near) | RSMA (IoU/near)   | RSMA dual_tx/525",
    ]
    sc_mean = {tag: {} for tag, _, _ in configs}
    sc_near = {tag: {} for tag, _, _ in configs}
    for tag, _, _ in configs:
        c_m = np.mean([r['mean'] for r in res[tag]['Common']])
        c_n = np.mean([r['near'] for r in res[tag]['Common'] if r['near'] is not None])
        s_m = np.mean([r['mean'] for r in res[tag]['Switch']])
        s_n = np.mean([r['near'] for r in res[tag]['Switch'] if r['near'] is not None])
        r_m = np.mean([r['mean'] for r in res[tag]['RSMA']])
        r_n = np.mean([r['near'] for r in res[tag]['RSMA'] if r['near'] is not None])
        d_tx = sum(r['dual_tx'] for r in res[tag]['RSMA'])
        lines.append(
            f"{tag:13s} | {c_m:6.3f}% / {c_n:6.3f}% | {s_m:6.3f}% / {s_n:6.3f}% | {r_m:6.3f}% / {r_n:6.3f}% | {d_tx}/525 ({100*d_tx/525:.2f}%)"
        )
        for pol in ('Common', 'Switch', 'RSMA'):
            sc_mean[tag][pol] = [np.mean([r['mean'] for r in res[tag][pol] if r['sc'] == sc]) for sc in sc_ids]
            sc_near[tag][pol] = [np.mean([r['near'] for r in res[tag][pol] if r['sc'] == sc and r['near'] is not None]) for sc in sc_ids]

    lines.append("\n=== FACTOR DECOMPOSITION ON RSMA (21-scene paired) ===")
    lines.append("  legacy8 effect (frozen_L8on - frozen_L8off) meanIoU: " + paired_ci(sc_mean['frozen_L8off']['RSMA'], sc_mean['frozen_L8on']['RSMA']))
    lines.append("  legacy8 effect (frozen_L8on - frozen_L8off) near15m: " + paired_ci(sc_near['frozen_L8off']['RSMA'], sc_near['frozen_L8on']['RSMA']))
    lines.append("  4out    effect (4out_L8off  - frozen_L8off) meanIoU: " + paired_ci(sc_mean['frozen_L8off']['RSMA'], sc_mean['4out_L8off']['RSMA']))
    lines.append("  4out    effect (4out_L8off  - frozen_L8off) near15m: " + paired_ci(sc_near['frozen_L8off']['RSMA'], sc_near['4out_L8off']['RSMA']))
    lines.append("  total   effect (4out_L8on   - frozen_L8off) meanIoU: " + paired_ci(sc_mean['frozen_L8off']['RSMA'], sc_mean['4out_L8on']['RSMA']))
    lines.append("  total   effect (4out_L8on   - frozen_L8off) near15m: " + paired_ci(sc_near['frozen_L8off']['RSMA'], sc_near['4out_L8on']['RSMA']))

    lines.append("\n=== RSMA - SWITCH BY CONFIG (21-scene paired) ===")
    for tag, _, _ in configs:
        lines.append(f"  [{tag:12s}] meanIoU: " + paired_ci(sc_mean[tag]['Switch'], sc_mean[tag]['RSMA']))
        lines.append(f"  [{tag:12s}] near15m: " + paired_ci(sc_near[tag]['Switch'], sc_near[tag]['RSMA']))

    txt = "\n".join(lines)
    (OUT / 'report.txt').write_text(txt, encoding='utf-8')
    (OUT / 'summary.json').write_text(json.dumps({
        'box_diff_mean': float(diff_box.mean()), 'box_diff_max': float(diff_box.max()),
        'hull_diff_mean': float(diff_hull.mean()), 'hull_diff_max': float(diff_hull.max()),
        'results': {tag: {pol: res[tag][pol] for pol in ('Common', 'Switch', 'RSMA')} for tag, _, _ in configs},
    }), encoding='utf-8')
    print(txt, flush=True)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        main()
