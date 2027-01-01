"""Stage 2 unified semantic-RSMA joint evaluation (fixed v2, train split ONLY).
Fixes all P0/P1 audit findings:
  1. Correct power-vector indexing: powr[np.add(ids, 1)] = (1-alpha)/len(ids)
     with runtime assertion matching W column powers.
  2. Identical posterior mean channel, variances, RZF regularization, samples S,
     and lower-quantile rate prediction (method='lower') via audit_radio.beams/rates.
  3. Consistent 5-slot block-fading channel G with large-scale gain estimation noise.
  4. Fair timing separation: shared plan_ms vs per-policy pack_ms (no asymmetric charge).
  5. Separate vehicle fairness metrics: has_pos_dem, got_complete, got_iou_gain.
Never touches val or test splits, never modifies existing formal models.
Run: python -u -B -m downlink.stage2_joint_eval [--all]
"""
import sys, json, time
from unittest.mock import patch
import numpy as np
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from . import audit_radio as ar
from . import audit_budget as ab
def requests_fast(g, name):
    for s in g:
        for o in s['o'].values(): o['ET'] = o[name] * o['rel']
from .joint_screen import phy, score
from .action_space import actions, step


def make_block_fading_slots(g, sc, fr, mix, fc, err, n_slots=5):
    """Return (los, dist, list of (H, G, post_fn)) for n_slots block-fading slots.
    G is fixed across slots; estimation noise uses large-scale gain consistent with ab.draw.
    """
    xy = np.array([s['xy'] for s in g])
    d = np.linalg.norm(xy, axis=1)
    env = np.random.default_rng([901, sc, fr])
    los = env.random(len(g)) < np.minimum(1, 18 / d + (1 - 18 / d) * np.exp(-d / 36)) if mix else np.ones(len(g), bool)
    shadow = env.normal(size=len(g)) * np.where(los, 4, 7.82) if mix else 0
    ds = np.maximum(10, d) if mix else d
    r = np.hypot(ds, 8.5)
    bp = 4 * 9 * 0.5 * fc * 1e9 / 3e8
    pl = 32.4 + 21 * np.log10(r) + 20 * np.log10(fc) + np.where(ds > bp, 19 * np.log10(r / np.hypot(bp, 8.5)), 0)
    loss = np.where(los, pl, np.maximum(pl, 35.3 * np.log10(r) + 22.4 + 21.3 * np.log10(fc))) + shadow
    gain = 10**(-loss[:, None] / 20)
    K = 4 * los[:, None]
    mu = gain * np.sqrt(K / (1 + K)) * np.array([2 * phy.steering(np.arctan2(y, x)) for x, y in xy])
    var = gain**2 / (1 + K)

    def make_post(m_mu, m_var, m_gain):
        def post(group, h, e, rng):
            den = (1 - e) * m_var + e * m_gain**2
            m = m_mu + np.sqrt(1 - e) * m_var / den * (h - np.sqrt(1 - e) * m_mu)
            v = m_var * e * m_gain**2 / den
            shape = (24, *m_mu.shape)
            return m, v, m + np.sqrt(v / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        return post

    rng_g = np.random.default_rng([84, sc, fr])
    def z_fn(rg):
        return (rg.standard_normal(mu.shape) + 1j * rg.standard_normal(mu.shape)) / np.sqrt(2)

    G = mu + np.sqrt(var) * (0.98 * z_fn(rng_g) + np.sqrt(1 - 0.98**2) * z_fn(rng_g))
    post_fn = make_post(mu, var, gain)
    slots = []
    for slot in range(n_slots):
        rng_e = rng_g if slot == 0 else np.random.default_rng([8400 + slot, sc, fr])
        H = np.sqrt(1 - err) * G + np.sqrt(err) * gain * z_fn(rng_e)
        slots.append((H, G, post_fn))
    return los, d, slots


def build_extra_mixed_candidates(g, H, err, rng_seed, res, alpha_grid):
    """Build additional mixed-mode (M) candidates using the EXACT SAME ar.posterior,
    ar.beams, ar.rates, and lower 10th-percentile rule as ar.plan().
    """
    n = len(g)
    h, var, S = ar.posterior(g, H, err, np.random.default_rng(rng_seed))
    p_rows = []
    for mask in range(1, 1 << n):
        ids = [i for i in range(n) if (mask >> i) & 1]
        for alpha in alpha_grid:
            powr = np.zeros(n + 1)
            powr[0] = alpha
            powr[np.add(ids, 1)] = (1.0 - alpha) / len(ids)
            assert np.isclose(powr.sum(), 1.0)
            p_rows.append(powr)
    p_ext = np.array(p_rows)
    W_ext = ar.beams(h, var, p_ext, True)
    # Verify beam column power support strictly matches powr support
    w_pow = (abs(W_ext)**2).sum(axis=1) / phy.PT
    assert np.allclose(w_pow > 1e-12, p_ext > 1e-12), "Power vector / beam support mismatch!"
    R = ar.rates(S, W_ext, res)
    cap_ext = np.quantile(R, 0.1, axis=0, method='lower')
    c = cap_ext[:, 0, 0] = cap_ext[:, :, 0].min(1)
    cap_ext[:, :, 0] = c[:, None]
    return p_ext, cap_ext, W_ext


def run_snapshot(g, case_pt, fc, mix, err, res, lookahead=False):
    sc, fr = g[0]['sc'], g[0]['fr']
    policies = {'Common': 'C', 'SDMA': 'P', 'Switch': 'CP', 'RSMA': 'CPM'}
    if lookahead:
        policies['RSMA-roll2'] = 'CPM'
    states = {k: ([{} for _ in g], [{} for _ in g]) for k in policies}

    with patch.object(phy, 'PT', case_pt), patch.object(ar, 'N', 180000 * 10**(-19.5)):
        los, dist, slot_draws = make_block_fading_slots(g, sc, fr, mix, fc, err, n_slots=5)
        requests_fast(g, 'feedback')
        base_iou = np.array([score(s, {}) for s in g])
        has_pos_dem = np.array([any(o['ET'][j] > 0 for o in s['o'].values() for j in (1, 2)) for s in g])
        got_complete = {k: np.zeros(len(g), bool) for k in policies}
        slot_ious = {k: [] for k in policies}
        pack_ms = {k: [] for k in policies}
        base_plan_ms = []
        ext_plan_ms = []
        mixed_cnt = {k: 0 for k in policies}
        split_cnt = {k: 0 for k in policies}
        alpha_grid = [0.5, 0.75, 0.85, 0.90, 0.95, 0.97, 0.985, 0.99]

        for slot in range(5):
            H, G, post = slot_draws[slot]
            rng_seed = [73, sc, fr] if not slot else [73, sc, fr, slot]
            with patch.object(ar, 'posterior', post):
                t0 = time.perf_counter()
                p_ref, v_ref, cap_ref, W_ref = ar.plan(g, H, err, rng_seed, refine=True, residual=res)
                t1 = time.perf_counter()
                p_ext, cap_ext, W_ext = build_extra_mixed_candidates(g, H, err, rng_seed, res, alpha_grid)
                t2 = time.perf_counter()
                base_plan_ms.append((t1 - t0) * 1000.0)
                ext_plan_ms.append((t2 - t1) * 1000.0)

                p = np.vstack([p_ref, p_ext])
                cap = np.vstack([cap_ref, cap_ext])
                W = np.vstack([W_ref, W_ext])
                actual = ar.rates(G[None], W, res)[0]
                cand = []
                for i, powr in enumerate(p):
                    ids = np.flatnonzero(powr[1:] > 0).tolist()
                    mode = 'C' if not ids else ('P' if powr[0] == 0 else 'M')
                    cand.append((mode, ids, cap[i], i, False))

                for tag, pol in policies.items():
                    state = states[tag]
                    prev_done = [d.copy() for d in state[0]]
                    ts = time.perf_counter()
                    acts = sorted(actions(g, state, cand, pol, True, True, 1, [1, 1]), key=lambda x: x[0], reverse=True)
                    act = acts[0] if acts else None
                    if tag == 'RSMA-roll2' and acts and slot < 4:
                        def roll_val(a_cand):
                            nxt = step(state, a_cand, False)
                            nxt_acts = actions(g, nxt, cand, pol, True, True, 1, [1, 1])
                            return 2.0 * a_cand[0][0] + max((x[0][0] for x in nxt_acts), default=0.0)
                        act = max(acts[:4], key=roll_val)
                    pack_ms[tag].append((time.perf_counter() - ts) * 1000.0)

                    if act:
                        _, pack, i, flags = act
                        if flags[0]:
                            mixed_cnt[tag] += 1
                        if flags[1]:
                            split_cnt[tag] += 1
                        states[tag] = step(state, (None, pack, actual[i], flags), True)
                        for u in range(len(g)):
                            if states[tag][0][u] != prev_done[u]:
                                got_complete[tag][u] = True
                    slot_ious[tag].append([score(s, d) for s, d in zip(g, states[tag][0])])

    out = {}
    for tag in policies:
        arr = np.array(slot_ious[tag])  # (5, K)
        car_mean = arr.mean(axis=0)
        delta = car_mean - base_iou
        out[tag] = dict(
            slot_mean=arr.mean(axis=1).tolist(),
            overall=float(arr.mean()),
            car_mean=car_mean.tolist(),
            delta=delta.tolist(),
            los=los.tolist(),
            has_pos_dem=has_pos_dem.tolist(),
            got_complete=got_complete[tag].tolist(),
            got_gain=(delta > 1e-6).tolist(),
            mixed=mixed_cnt[tag],
            split=split_cnt[tag],
            pack_ms=pack_ms[tag],
            base_plan_ms=base_plan_ms,
            ext_plan_ms=ext_plan_ms,
        )
    return out


def summarize(records, sc_list, name, res, tags):
    lines = []
    lines.append(f"\n=== {name} (fixed v2) | SIC residual={res} ({'ideal' if res==0 else f'{int(-10*np.log10(res))} dB'}) | {len(records)} snaps / {len(sc_list)} scenes ===")
    bplan = np.concatenate([np.array(r['RSMA']['base_plan_ms']) for r in records])
    eplan = np.concatenate([np.array(r['RSMA']['ext_plan_ms']) for r in records])
    lines.append(f"  [Timing] shared ar.plan P50={np.percentile(bplan,50):.1f}ms  extra_mixed P50={np.percentile(eplan,50):.1f}ms")
    lines.append(f"{'policy':11s} | {'meanIoU':8s} | {'s1':5s} {'s2':5s} {'s3':5s} {'s4':5s} {'s5':5s} | {'P10':5s} {'min':5s} | {'LOS+':6s} {'NLOS+':6s} | {'noCmp%':6s} {'noGn%':6s} | {'mx/sp':7s} | {'pkP50':5s}")
    by_tag_sc = {}
    for tag in tags:
        smat = np.array([r[tag]['slot_mean'] for r in records]) * 100
        car_all = np.concatenate([np.array(r[tag]['car_mean']) for r in records]) * 100
        d_all = np.concatenate([np.array(r[tag]['delta']) for r in records]) * 100
        los_all = np.concatenate([np.array(r[tag]['los'], bool) for r in records])
        dem_all = np.concatenate([np.array(r[tag]['has_pos_dem'], bool) for r in records])
        cmp_all = np.concatenate([np.array(r[tag]['got_complete'], bool) for r in records])
        gn_all = np.concatenate([np.array(r[tag]['got_gain'], bool) for r in records])
        los_d = d_all[los_all].mean() if los_all.any() else 0.0
        nlos_d = d_all[~los_all].mean() if (~los_all).any() else 0.0
        no_cmp = float((~cmp_all[dem_all]).mean() * 100) if dem_all.any() else 0.0
        no_gn = float((~gn_all[dem_all]).mean() * 100) if dem_all.any() else 0.0
        mx = sum(r[tag]['mixed'] for r in records)
        sp = sum(r[tag]['split'] for r in records)
        pk = np.concatenate([np.array(r[tag]['pack_ms']) for r in records])
        lines.append(
            f"{tag:11s} | {smat.mean():7.3f}% | "
            f"{smat[:,0].mean():5.2f} {smat[:,1].mean():5.2f} {smat[:,2].mean():5.2f} {smat[:,3].mean():5.2f} {smat[:,4].mean():5.2f} | "
            f"{np.percentile(car_all,10):5.2f} {car_all.min():5.2f} | "
            f"{los_d:+5.2f} {nlos_d:+5.2f} | {no_cmp:5.1f}% {no_gn:5.1f}% | {mx:3d}/{sp:<3d} | {np.percentile(pk,50):5.2f}"
        )
        sc_means = [np.mean([r[tag]['overall'] * 100 for r in records if r['_sc'] == sc]) for sc in sc_list]
        by_tag_sc[tag] = np.array(sc_means)

    for ref in ['Common', 'SDMA', 'Switch']:
        diff = by_tag_sc['RSMA'] - by_tag_sc[ref]
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
        h = student_t.ppf(0.975, len(diff) - 1) * se if len(diff) > 1 else 0.0
        lines.append(f"  RSMA - {ref:6s}: {diff.mean():+.3f} pp  95% CI [{diff.mean()-h:+.3f}, {diff.mean()+h:+.3f}]  (win={int((diff>0).sum())}/{len(diff)})")
    if 'RSMA-roll2' in tags:
        diff = by_tag_sc['RSMA-roll2'] - by_tag_sc['RSMA']
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
        h = student_t.ppf(0.975, len(diff) - 1) * se if len(diff) > 1 else 0.0
        lines.append(f"  RSMA-roll2 - RSMA: {diff.mean():+.3f} pp  95% CI [{diff.mean()-h:+.3f}, {diff.mean()+h:+.3f}]")
    lines.append("  (Note: LOS+/NLOS+ are gains vs local sensing; noCmp%=pos-demand cars with 0 complete records; noGn%=0 IoU gain)")
    return "\n".join(lines)


def main():
    use_all = '--all' in sys.argv
    groups = ar.demand()
    sc_all = sorted({g[0]['sc'] for g in groups})
    sc_use = sc_all if use_all else sc_all[:10]
    groups = [g for g in groups if g[0]['sc'] in sc_use]
    print(f"Stage 2 unified semantic-RSMA eval (fixed v2, train-only): {len(groups)} snapshots across {len(sc_use)} scenes", flush=True)

    cases = [
        ('microMix', 10**(-0.6) * 0.009, 4.0, True),
        ('scaledLOS', 0.126 * 0.018, 5.9, False),
    ]
    report = []
    raw = []
    for name, pt, fc, mix in cases:
        for res in [0.0, 1e-4, 1e-3]:
            do_roll = (name == 'microMix' and res == 1e-4)
            tags = ['Common', 'SDMA', 'Switch', 'RSMA'] + (['RSMA-roll2'] if do_roll else [])
            recs = []
            for g in groups:
                r = run_snapshot(g, pt, fc, mix, 0.02, res, lookahead=do_roll)
                r['_sc'] = g[0]['sc']
                r['_fr'] = g[0]['fr']
                recs.append(r)
                raw.append(dict(case=name, res=res, sc=g[0]['sc'], fr=g[0]['fr'], data={k: r[k] for k in tags}))
            txt = summarize(recs, sc_use, name, res, tags)
            print(txt, flush=True)
            report.append(txt)

    (ar.OUT / 'stage2_fixed_summary.txt').write_text("\n".join(report), encoding='utf-8')
    (ar.OUT / 'stage2_fixed_results.json').write_text(json.dumps(raw), encoding='utf-8')
    print(f"\nSaved to {ar.OUT / 'stage2_fixed_summary.txt'} and stage2_fixed_results.json", flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
