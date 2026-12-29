"""Frozen-state 2x2 offline error decomposition (train dev 21 scenes, 509 states).

Fixes ALL 509 states, candidate beams, powers, user subsets, packed packets, and fragments
from mode_check.py. ONLY varies the information used to RANK/SELECT among the fixed {C, P, M}
candidate actions:
  A: pred_sem + est_decode   (online deployable baseline; matches mode_check.json)
  B: true_sem + est_decode   (eliminates semantic prediction error under est decoding)
  C: pred_sem + true_decode  (eliminates channel outage error under pred semantics)
  D: true_sem + true_decode  (full oracle over the same fixed candidates)

All four picks are evaluated by TRUE delivered driving-relevant utility delta (x100).
No re-packing, no power re-optimization, no training, no model edits, no blind split.
Run: python -u -B -m downlink.error_decomp_2x2
"""
import json
from unittest.mock import patch
import numpy as np
import torch
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from .hppo_pilot import Policy, OUT, observe, a, TRAIN, reference, utility
from .step2b import power
from .mode_check import force_pm


def pred_utility(group, done):
    """Sum of predicted driving-relevant utility using frozen ExtraTrees base predictions."""
    return float(np.mean([
        sum(float(s['o'][k]['rel'] * (s['o'][k]['base'][lvl] - s['o'][k]['base'][0]))
            for k, lvl in ch.items())
        for s, ch in zip(group, done, strict=True)
    ]))


def apply_est_decode(state, act):
    """Simulate packet delivery assuming estimated rates succeed (no outage)."""
    done = [d.copy() for d in state[0]]
    for size, items, is_c in act[1]:
        for u, k, j, take, left in items:
            if take == left:
                done[u][k] = j
    return done


def pick_best(score_dict):
    """Deterministic tie-breaking in canonical order C, P, M."""
    return max(('C', 'P', 'M'), key=lambda m: score_dict[m] if m in score_dict else (-1e30, -1e30))


def paired_ci(vals):
    arr = np.asarray(vals, dtype=float)
    m = float(arr.mean())
    if len(arr) < 2:
        return m, m, m
    se = arr.std(ddof=1) / np.sqrt(len(arr))
    h = float(student_t.ppf(0.975, len(arr) - 1) * se)
    return m, m - h, m + h


def analyze_block(rows, key_list, sc_list, title):
    lines = [f"\n=== {title} (21 scenes, n_eval={len(rows)*len(key_list)}) ==="]
    lines.append(f"{'scheme':20s} | {'util*100':9s} | {'vs C':8s} | {'acc_vs_D':8s} | {'imp>C%':7s} | {'loss<C%':7s} | {'C/P/M picks':13s}")

    # Collect per-scene means for paired CIs
    by_sc = {s: {sc: [] for sc in sc_list} for s in ('C', 'A', 'B', 'C_inf', 'D')}
    for r in rows:
        sc = r['sc']
        for k in key_list:
            d = r[k]
            by_sc['C'][sc].append(d['actual']['C'])
            by_sc['A'][sc].append(d['actual'][d['pick_A']])
            by_sc['B'][sc].append(d['actual'][d['pick_B']])
            by_sc['C_inf'][sc].append(d['actual'][d['pick_C']])
            by_sc['D'][sc].append(d['actual'][d['pick_D']])

    sc_arr = {s: np.array([np.mean(by_sc[s][sc]) for sc in sc_list]) for s in by_sc}
    c_mean = float(np.mean([r[k]['actual']['C'] for r in rows for k in key_list]))
    lines.append(f"{'Always-C (ref)':20s} | {c_mean:9.5f} | {'+0.00000':>8s} | {'—':>8s} | {'0.0%':>7s} | {'0.0%':>7s} | {len(rows)*len(key_list):4d}/   0/   0")

    label_map = [
        ('A', 'A (predSem+estDec)'),
        ('B', 'B (trueSem+estDec)'),
        ('C_inf', 'C (predSem+trueDec)'),
        ('D', 'D (trueSem+trueDec)'),
    ]
    pk_key_map = {'A': 'pick_A', 'B': 'pick_B', 'C_inf': 'pick_C', 'D': 'pick_D'}
    for sk, label in label_map:
        pk = pk_key_map[sk]
        vals = [r[k]['actual'][r[k][pk]] for r in rows for k in key_list]
        c_vals = [r[k]['actual']['C'] for r in rows for k in key_list]
        d_modes = [r[k]['pick_D'] for r in rows for k in key_list]
        p_modes = [r[k][pk] for r in rows for k in key_list]
        acc = 100.0 * sum(a_m == b_m for a_m, b_m in zip(p_modes, d_modes)) / len(p_modes)
        imp = 100.0 * sum(v > c + 1e-12 for v, c in zip(vals, c_vals)) / len(vals)
        los = 100.0 * sum(v < c - 1e-12 for v, c in zip(vals, c_vals)) / len(vals)
        cnt = [p_modes.count(m) for m in 'CPM']
        lines.append(
            f"{label:20s} | {np.mean(vals):9.5f} | {np.mean(vals)-c_mean:+8.5f} | "
            f"{acc:7.2f}% | {imp:6.2f}% | {los:6.2f}% | {cnt[0]:4d}/{cnt[1]:4d}/{cnt[2]:4d}"
        )

    # 2x2 decomposition with scene-level 95% CIs
    sem = sc_arr['B'] - sc_arr['A']
    ch = sc_arr['C_inf'] - sc_arr['A']
    inter = (sc_arr['D'] - sc_arr['C_inf']) - (sc_arr['B'] - sc_arr['A'])
    tot = sc_arr['D'] - sc_arr['A']
    a_vs_c = sc_arr['A'] - sc_arr['C']

    lines.append("\n  2x2 Error Decomposition (scene-level mean & 95% CI, utility*100):")
    for nm, vec in [
        ('A - Always-C (deployable gain)', a_vs_c),
        ('D - A (total oracle gap)', tot),
        ('  B - A (semantic pred error)', sem),
        ('  C - A (channel est error)', ch),
        ('  (D-C)-(B-A) (interaction)', inter),
    ]:
        m, lo, hi = paired_ci(vec)
        lines.append(f"    {nm:32s}: {m:+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]")

    # Also share of total oracle gap on pooled states
    tot_p = float(tot.mean())
    if abs(tot_p) > 1e-9:
        lines.append(
            f"  Share of (D-A): semantic={100*sem.mean()/tot_p:.1f}%, "
            f"channel={100*ch.mean()/tot_p:.1f}%, interaction={100*inter.mean()/tot_p:.1f}%"
        )

    # Opportunity subset: states where D strictly beats Always-C
    opp = [(r[k], r[k]['actual']['C'], r[k]['actual'][r[k]['pick_D']])
           for r in rows for k in key_list
           if r[k]['actual'][r[k]['pick_D']] > r[k]['actual']['C'] + 1e-12]
    if opp:
        lines.append(f"  Strict-opportunity subset (D > C): {len(opp)}/{len(rows)*len(key_list)} ({100*len(opp)/(len(rows)*len(key_list)):.1f}%)")
        for sk, label in label_map[:3]:
            pk = pk_key_map[sk]
            hit_d = sum(d[pk] == d['pick_D'] for d, _, _ in opp)
            imp_c = sum(d['actual'][d[pk]] > c + 1e-12 for d, c, _ in opp)
            lines.append(f"    {label:20s}: match_D={hit_d}/{len(opp)} ({100*hit_d/len(opp):.1f}%), beat_C={imp_c}/{len(opp)} ({100*imp_c/len(opp):.1f}%)")

    return "\n".join(lines)


@torch.inference_mode()
def main():
    model, groups = a.data()
    old = json.loads((OUT / 'power_audit.json').read_text())
    mc_old = json.loads((OUT / 'mode_check.json').read_text())
    assert len(groups) == 105 and not (set(TRAIN) & {g[0]['sc'] for g in groups})

    nets = {'search': None}
    for i in range(3):
        net = Policy()
        net.load_state_dict(torch.load(OUT / f'hppo{i}.pt', weights_only=True))
        net.mode.register_forward_hook(force_pm)
        nets[str(i)] = net.eval()

    rows = []
    for g in groups:
        a.encode(model, g)
        tab = reference(g)
        state = a.empty(g)
        led = {}
        for t, (H, G, post) in enumerate(a.slots(g)):
            x = observe(g, state, H, t)
            if x is None:
                continue
            prev = old[len(rows)]
            mc_prev = mc_old[len(rows)]
            assert (prev['sc'], prev['fr'], prev['t']) == (g[0]['sc'], g[0]['fr'], t)
            init_true = utility(tab, state[0])
            init_pred = pred_utility(g, state[0])
            row = dict(sc=prev['sc'], fr=prev['fr'], t=t)

            for k, net in nets.items():
                if net is None:
                    cand, W = a.fast(g, H, post, t, 'CPM')
                else:
                    j, z, _, _ = net(x[None].expand(2, -1, -1), greedy=True)
                    h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
                    choices = [power(idx_j, v, len(g)) for idx_j, v in zip([0, *j.tolist()], [None, *z.numpy()])]
                    W = a.ar.beams(h, var, np.stack([p for p, _ in choices]), True)
                    cap = np.partition(a.ar.rates(S, W, a.RES), 2, axis=0)[2]
                    cand = [(m, ids, cap[i], i) for i, (m, (_, ids)) in enumerate(zip('CPM', choices))]

                acts = {m: a.select(g, state, m, cand) for m in 'CPM'}
                score_A, score_B, score_C, score_D = {}, {}, {}, {}
                actual_vals = {}
                for m, act in acts.items():
                    if act is None:
                        continue
                    w = W[act[2]]
                    d_true, ld_true, _ = a.apply(state, led, act, 'CPM', w, G, t)
                    d_est = apply_est_decode(state, act)
                    val_true = float(100.0 * (utility(tab, d_true[0]) - init_true))
                    actual_vals[m] = val_true

                    # A: pred_sem + est_decode (use exact online ranking key (gain, progress))
                    score_A[m] = (float(act[0][0]), float(act[0][1]))
                    # B: true_sem + est_decode (tie-break by progress)
                    score_B[m] = (float(100.0 * (utility(tab, d_est) - init_true)), float(act[0][1]))
                    # C: pred_sem + true_decode (tie-break by progress)
                    score_C[m] = (float(100.0 * (pred_utility(g, d_true[0]) - init_pred)), float(act[0][1]))
                    # D: true_sem + true_decode (tie-break by progress)
                    score_D[m] = (val_true, float(act[0][1]))

                    if m == 'C' and k == 'search':
                        next_state = (d_true, ld_true)

                # Match mode_check.py exact tie-breaking for A via a.select(..., 'CPM', cand)
                winner_A = a.select(g, state, 'CPM', cand)
                pick_A = winner_A[3][-1]
                pick_B = pick_best(score_B)
                pick_C = pick_best(score_C)
                pick_D = pick_best(score_D)

                # Verify exact consistency with mode_check.json
                assert pick_A == mc_prev[k]['pick'], (prev, k, pick_A, mc_prev[k]['pick'])
                assert np.isclose(actual_vals['C'], mc_prev[k]['actual']['C'], atol=1e-10)
                assert np.isclose(actual_vals[pick_A], mc_prev[k]['actual'][pick_A], atol=1e-10)

                row[k] = dict(
                    actual=actual_vals,
                    pick_A=pick_A, pick_B=pick_B, pick_C=pick_C, pick_D=pick_D,
                )

            state, led = next_state
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"  progress {len(rows)}/509", flush=True)

    assert len(rows) == 509
    sc_list = sorted({r['sc'] for r in rows})
    report = [
        "Frozen-state 2x2 Offline Error Decomposition (microMix, 40 dB SIC, 509 states / 21 train dev scenes)",
        "Note: A is online deployable. B, C, D use offline oracle info for ranking ONLY (never deployable).",
        analyze_block(rows, ['search'], sc_list, "Math Search 3 Mode Reps"),
        analyze_block(rows, ['0', '1', '2'], sc_list, "HPPO 3 Candidates (pooled 3 seeds)"),
        analyze_block(rows, ['0'], sc_list, "HPPO Seed 0"),
        analyze_block(rows, ['1'], sc_list, "HPPO Seed 1"),
        analyze_block(rows, ['2'], sc_list, "HPPO Seed 2"),
    ]
    txt = "\n".join(report)
    print(txt, flush=True)
    (OUT / 'error_decomp_2x2.txt').write_text(txt, encoding='utf-8')
    (OUT / 'error_decomp_2x2.json').write_text(json.dumps(rows), encoding='utf-8')
    print(f"\nSaved to {OUT / 'error_decomp_2x2.txt'} and error_decomp_2x2.json", flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    a.cv2.setNumThreads(1)
    with threadpool_limits(1), patch.object(a.ar, 'N', a.NOISE), patch.object(a.ar.phy, 'PT', a.PT):
        main()
