"""Confirmatory supplement on the 37 previously-viewed algorithm-holdout scenes (order[15:]).

IMPORTANT: These 37 scenes were already viewed by holdout37_final.py.
This script is a frozen confirmatory supplement (NOT a fresh blind test):
zero retraining of DRL solvers, zero tuning, zero edits to frozen files.

Fills the missing baselines requested in audit:
  Part A (MA baselines under Graded NoFB-Rel, fair 2U-NOMA):
    OMA-TDMA, SDMA, NOMA-2U, Common, Switch, RSMA  (focus: RSMA - Switch)
  Part B (Semantic ablations under frozen RSMA):
    Full-2D-zlib, Box-Only, Hull-Only, Dist-Only, NoFB-NoRel, NoFB-Rel

Run: python -u -B -m downlink.holdout37_supplement
"""
import collections
import json
import time
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest, t as student_t, wilcoxon
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from . import audit_radio as ar
from . import evaluate as ev
from .audit_motion import motion
from .joint_screen import ROOT, load, phy, score
from .stage2_joint_eval import build_extra_mixed_candidates, make_block_fading_slots
from .stage3_step1_fixed import (
    build_noma_candidates_fair,
    noma_actual_rates,
    score_std_and_near15,
    select_noma_action,
    select_rsma_action,
    step_noma_ledger,
    step_rsma_ledger,
)
from .watch01 import TRAIN

OUT = ar.OUT / 'holdout37_supplement'


def fit_level4_predictor():
    """Fit exact 4-output ExtraTreesRegressor from stage3_step1_fixed on FIT={15,26,39} only."""
    m = json.loads((ROOT / 'tmp_motion_audit.json').read_text())
    fit_ids = sorted(ar.FIT)
    data = load([('train', i) for i in fit_ids], codec=ev.codec)
    by_key = collections.defaultdict(list)
    for s in data:
        by_key[(s['sc'], s['fr'])].append(s)
    groups = [by_key[k] for k in sorted(by_key)]

    X, Y = [], []
    for g in groups:
        key = f"{g[0]['sc']}/{g[0]['fr']}"
        for s, car_id in zip(g, m[key], strict=True):
            s['car'] = car_id
            fix_k = f"fix/{key}/{car_id}"
            if fix_k in m:
                s['xy'] = np.array(m[fix_k])
            ch = dict.fromkeys(s['o'], 1)
            for k, o in s['o'].items():
                X.append(o['f'][:6])
                y = np.array([score(s, ch | {k: j}) for j in (0, 1, 2, 4)])
                Y.append(y - y[0])
    model = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=8, random_state=0).fit(
        np.array(X), np.array(Y)
    )
    return model


def load_holdout37_for_supplement():
    """Load exact 37 scenes order[15:] with evaluate.py zlib full-point codec (level 4)."""
    plan = json.loads((ar.OUT / 'watch04/plan.json').read_text())
    ids = list(plan['order'][15:])
    assert len(ids) == 37 and len(set(ids)) == 37
    assert not (set(ids) & (set(TRAIN) | set(plan['order'][:15])))

    raw = load([('train', i) for i in ids], codec=ev.codec)
    gs = [
        [s for s in raw if s['sc'] == i and s['fr'] == t]
        for i in ids
        for t in (10, 30, 50, 70, 90)
    ]
    assert len(gs) == 37 * 5 and all(1 <= len(g) <= 5 for g in gs)

    meta = motion(gs)
    model = fit_level4_predictor()
    X, obs = [], []
    for g in gs:
        for s in g:
            for k, o in s['o'].items():
                d, v = meta[f"{s['sc']}/{s['fr']}/{s['car']}/{k}"]
                d_arr = np.array(d, float)
                v_arr = np.zeros(2) if v is None else np.array(v, float)
                t = np.clip(-np.dot(d_arr, v_arr) / max(v_arr @ v_arr, 1e-9), 0, 2)
                r = np.linalg.norm(d_arr + t * v_arr)
                o['rel'] = float(max(0.0, 1.0 - r / 30.0))
                X.append(o['f'][:6])
                obs.append(o)

    preds = model.predict(np.array(X))
    for o, pred in zip(obs, preds, strict=True):
        o['base'] = {0: 0.0, 1: float(pred[1]), 2: float(pred[2]), 4: float(pred[3])}
    return gs, ids


def run_snapshot(g, pt, fc, mix, err, res):
    sc, fr = g[0]['sc'], g[0]['fr']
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
    all_keys = [('MA', t) for t, _ in ma_specs] + [('SEM', t) for t, _, _ in sem_specs]
    states = {k: ([{} for _ in g], [{} for _ in g]) for k in all_keys}
    ledgers = {k: {} for k in all_keys}
    slot_std = {k: [] for k in all_keys}
    slot_n15 = {k: [] for k in all_keys}
    stats = {
        k: dict(
            sent_c=0, sent_p=0, rx_c=0, rx_p=0, eff_c=0, eff_p=0,
            out_c=0, out_p=0, cross_same=0, cross_diff=0,
            box_done=0, hull_done=0,
        )
        for k in all_keys
    }
    alpha_grid = [0.5, 0.75, 0.85, 0.90, 0.95, 0.97, 0.985, 0.99]

    with patch.object(phy, 'PT', pt), patch.object(ar, 'N', 180000 * 10**(-19.5)):
        _, _, slot_draws = make_block_fading_slots(g, sc, fr, mix, fc, err, n_slots=5)
        for slot in range(5):
            H, G, post = slot_draws[slot]
            rng_seed = [73, sc, fr] if not slot else [73, sc, fr, slot]
            with patch.object(ar, 'posterior', post):
                p_ref, _, cap_ref, W_ref = ar.plan(g, H, err, rng_seed, refine=True, residual=res)
                p_ext, cap_ext, W_ext = build_extra_mixed_candidates(g, H, err, rng_seed, res, alpha_grid)
                noma_cands = build_noma_candidates_fair(g, H, err, rng_seed, res)

                p = np.vstack([p_ref, p_ext])
                cap = np.vstack([cap_ref, cap_ext])
                W = np.vstack([W_ref, W_ext])
                actual = ar.rates(G[None], W, res)[0]
                cands = []
                for i, powr in enumerate(p):
                    ids = np.flatnonzero(powr[1:] > 0).tolist()
                    mode = 'C' if not ids else ('P' if powr[0] == 0 else 'M')
                    cands.append((mode, ids, cap[i], i))

                # Part A: MA baselines under NoFB-Rel
                for tag, pol in ma_specs:
                    key = ('MA', tag)
                    if pol == 'N':
                        act = select_noma_action(g, states[key], noma_cands, (1, 2), 'nofb_rel')
                        if act:
                            _, pkts, idx = act
                            nc = noma_cands[idx]
                            act_r = noma_actual_rates(G, nc, res)
                            states[key], ledgers[key], st = step_noma_ledger(
                                states[key], pkts, nc, act_r, ledgers[key], slot
                            )
                            for sk, sv in st.items():
                                stats[key][sk] += sv
                    else:
                        act = select_rsma_action(g, states[key], cands, pol, (1, 2), 'nofb_rel')
                        if act:
                            _, pkts, idx, _ = act
                            states[key], ledgers[key], st = step_rsma_ledger(
                                states[key], pkts, actual[idx], ledgers[key], slot
                            )
                            for sk, sv in st.items():
                                stats[key][sk] += sv
                    pairs = [score_std_and_near15(s, d) for s, d in zip(g, states[key][0])]
                    slot_std[key].append([x[0] for x in pairs])
                    nvals = [x[1] for x in pairs if x[1] is not None]
                    slot_n15[key].append(float(np.mean(nvals)) if nvals else None)

                # Part B: Semantic ablations under frozen RSMA
                for tag, levels, sem_mode in sem_specs:
                    key = ('SEM', tag)
                    act = select_rsma_action(g, states[key], cands, 'CPM', levels, sem_mode)
                    if act:
                        _, pkts, idx, _ = act
                        states[key], ledgers[key], st = step_rsma_ledger(
                            states[key], pkts, actual[idx], ledgers[key], slot
                        )
                        for sk, sv in st.items():
                            stats[key][sk] += sv
                    pairs = [score_std_and_near15(s, d) for s, d in zip(g, states[key][0])]
                    slot_std[key].append([x[0] for x in pairs])
                    nvals = [x[1] for x in pairs if x[1] is not None]
                    slot_n15[key].append(float(np.mean(nvals)) if nvals else None)

    out = {'sc': sc, 'fr': fr, 'MA': {}, 'SEM': {}}
    for grp, tag in all_keys:
        arr = np.array(slot_std[(grp, tag)])
        nv = [x for x in slot_n15[(grp, tag)] if x is not None]
        out[grp][tag] = dict(
            slot_mean=arr.mean(axis=1).tolist(),
            overall=float(arr.mean()),
            near15_mean=float(np.mean(nv)) if nv else None,
            car_mean=arr.mean(axis=0).tolist(),
            stats=stats[(grp, tag)],
        )
    return out


def paired_stats(vals_a, vals_b):
    d = np.array(vals_a, float) - np.array(vals_b, float)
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
    return m, m - hw, m + hw, pos, tie, neg, p_sign, p_wilc


def format_report(records, sc_list):
    lines = [
        f"=== HOLDOUT37 CONFIRMATORY SUPPLEMENT (order[15:], {len(records)} snaps / {len(sc_list)} scenes) ===",
        "NOTE: Previously-viewed 37 scenes — confirmatory supplement ONLY, NOT a fresh blind test.",
        "Frozen physical layer: microMix, 4 GHz/20 MHz, 2.261 mW/RB, 9 dB NF, err=0.02, SIC res=1e-4 (40 dB).",
    ]

    lines.append("\n=== Part A: Multiple-Access Baselines (Graded, NoFB-Rel, fair 2U-NOMA) ===")
    lines.append(
        f"{'policy':9s} | {'meanIoU':8s} | {'near15m':8s} | {'P10':5s} | {'sentC/P':10s} | {'effC/P':10s} | {'effC%':6s} | {'sm/df':7s} | {'outC/P':7s}"
    )
    ma_tags = ['OMA-TDMA', 'SDMA', 'NOMA-2U', 'Common', 'Switch', 'RSMA']
    ma_sc, ma_n15_sc = {}, {}
    for tag in ma_tags:
        smat = np.array([r['MA'][tag]['slot_mean'] for r in records]) * 100
        nvals = [r['MA'][tag]['near15_mean'] * 100 for r in records if r['MA'][tag]['near15_mean'] is not None]
        car_all = np.concatenate([np.array(r['MA'][tag]['car_mean']) for r in records]) * 100
        def avg(k): return float(np.mean([r['MA'][tag]['stats'][k] for r in records]))
        eff_c, eff_p = avg('eff_c'), avg('eff_p')
        eff_pct = 100.0 * eff_c / max(1.0, eff_c + eff_p)
        cs = sum(r['MA'][tag]['stats']['cross_same'] for r in records)
        cd = sum(r['MA'][tag]['stats']['cross_diff'] for r in records)
        oc = sum(r['MA'][tag]['stats']['out_c'] for r in records)
        op = sum(r['MA'][tag]['stats']['out_p'] for r in records)
        lines.append(
            f"{tag:9s} | {smat.mean():7.3f}% | {np.mean(nvals):7.3f}% | {np.percentile(car_all, 10):5.2f} | "
            f"{avg('sent_c'):4.0f}/{avg('sent_p'):<5.0f} | {eff_c:4.0f}/{eff_p:<5.0f} | "
            f"{eff_pct:5.1f}% | {cs:3d}/{cd:<3d} | {oc:3d}/{op:<3d}"
        )
        ma_sc[tag] = [np.mean([r['MA'][tag]['overall'] * 100 for r in records if r['sc'] == sc]) for sc in sc_list]
        ma_n15_sc[tag] = [
            np.mean([r['MA'][tag]['near15_mean'] * 100 for r in records if r['sc'] == sc and r['MA'][tag]['near15_mean'] is not None])
            for sc in sc_list
        ]

    lines.append("\n  Paired diffs vs RSMA (37-scene level, 95% t-CI, W/T/L, two-sided sign & Wilcoxon p):")
    for ref in ['OMA-TDMA', 'SDMA', 'NOMA-2U', 'Common', 'Switch']:
        m, lo, hi, w, t, l, ps, pw = paired_stats(ma_sc['RSMA'], ma_sc[ref])
        lines.append(
            f"    RSMA - {ref:8s} (meanIoU): {m:+.3f} pp [{lo:+.3f}, {hi:+.3f}] W/T/L={w}/{t}/{l} sign_p={ps:.4f} wilc_p={pw:.4f}"
        )
        m15, lo15, hi15, w15, t15, l15, ps15, pw15 = paired_stats(ma_n15_sc['RSMA'], ma_n15_sc[ref])
        if ref in ('Common', 'Switch'):
            lines.append(
                f"    RSMA - {ref:8s} (near15m): {m15:+.3f} pp [{lo15:+.3f}, {hi15:+.3f}] W/T/L={w15}/{t15}/{l15} sign_p={ps15:.4f} wilc_p={pw15:.4f}"
            )

    lines.append("\n=== Part B: Semantic Ablations under frozen RSMA ===")
    lines.append(
        f"{'variant':12s} | {'meanIoU':8s} | {'near15m':8s} | {'s1':5s} {'s5':5s} | {'sent/sn':7s} | {'eff/sn':7s} | {'box/hull':9s}"
    )
    sem_tags = ['Full-2D-zlib', 'Box-Only', 'Hull-Only', 'Dist-Only', 'NoFB-NoRel', 'NoFB-Rel']
    sem_sc, sem_n15_sc = {}, {}
    for tag in sem_tags:
        smat = np.array([r['SEM'][tag]['slot_mean'] for r in records]) * 100
        nvals = [r['SEM'][tag]['near15_mean'] * 100 for r in records if r['SEM'][tag]['near15_mean'] is not None]
        sent = np.mean([r['SEM'][tag]['stats']['sent_c'] + r['SEM'][tag]['stats']['sent_p'] for r in records])
        eff = np.mean([r['SEM'][tag]['stats']['eff_c'] + r['SEM'][tag]['stats']['eff_p'] for r in records])
        bd = sum(r['SEM'][tag]['stats']['box_done'] for r in records)
        hd = sum(r['SEM'][tag]['stats']['hull_done'] for r in records)
        lines.append(
            f"{tag:12s} | {smat.mean():7.3f}% | {np.mean(nvals):7.3f}% | {smat[:,0].mean():5.2f} {smat[:,4].mean():5.2f} | "
            f"{sent:7.0f} | {eff:7.0f} | {bd:4d}/{hd:<4d}"
        )
        sem_sc[tag] = [np.mean([r['SEM'][tag]['overall'] * 100 for r in records if r['sc'] == sc]) for sc in sc_list]
        sem_n15_sc[tag] = [
            np.mean([r['SEM'][tag]['near15_mean'] * 100 for r in records if r['sc'] == sc and r['SEM'][tag]['near15_mean'] is not None])
            for sc in sc_list
        ]

    lines.append("\n  Paired diffs vs NoFB-Rel (37-scene level, 95% t-CI, W/T/L, sign_p, wilc_p):")
    for ref in ['Full-2D-zlib', 'Box-Only', 'Hull-Only', 'Dist-Only', 'NoFB-NoRel']:
        m, lo, hi, w, t, l, ps, pw = paired_stats(sem_sc['NoFB-Rel'], sem_sc[ref])
        m15, lo15, hi15, w15, t15, l15, ps15, pw15 = paired_stats(sem_n15_sc['NoFB-Rel'], sem_n15_sc[ref])
        lines.append(
            f"    NoFB-Rel - {ref:12s}: IoU {m:+.3f} [{lo:+.3f},{hi:+.3f}] {w}/{t}/{l} p={pw:.4f} | "
            f"near15m {m15:+.3f} [{lo15:+.3f},{hi15:+.3f}] {w15}/{t15}/{l15} p={pw15:.4f}"
        )
    return "\n".join(lines)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'report.txt').exists(), 'holdout37_supplement already exists'
    print("Loading 37 holdout scenes with evaluate.py zlib full-point codec ...", flush=True)
    groups, ids = load_holdout37_for_supplement()
    print(f"Loaded {len(groups)} snapshots / {len(ids)} scenes ({time.perf_counter() - t0:.1f}s)", flush=True)
    pt, fc, mix, err, res = 10**(-0.6) * 0.009, 4.0, True, 0.02, 1e-4
    records = []
    for i, g in enumerate(groups, 1):
        records.append(run_snapshot(g, pt, fc, mix, err, res))
        if i % 37 == 0 or i == len(groups):
            print(f"  progress {i}/{len(groups)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    txt = format_report(records, ids)
    print("\n" + txt, flush=True)
    (OUT / 'report.txt').write_text(txt, encoding='utf-8')
    (OUT / 'summary.json').write_text(json.dumps({'ids': ids, 'records': records}), encoding='utf-8')


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
