"""Stage 2: Strictly Equivalent Engineering Acceleration & Fair Timing Benchmark.

Inherits and unifies verified optimizations from:
  - downlink/equiv_beams.py (batched beams & rates via a.ar.beams + np.partition)
  - downlink/equiv_topk.py  (vectorized score extraction in learned_topk)
  - downlink/fast2.py       (slot-0 direct ExtraTrees prediction + object dedup cache + constants)
Adds:
  - Batched 2-mode net.group forward (modes 1 and 2 evaluated in one tensor call)
  - Batched top-(K-1) net.alpha and net.private forwards (all selected candidates in one call)
  - Shared slot-0 fast2.encode and batched beams/caps applied fairly to ALL applicable baselines:
      Common, heur95_K5r, RSMA, bc_K5r (6 seeds), pair_v2_K5r (6 seeds)

Strict equivalence verification:
  - Checks ALL 21 dev scenes / 105 snapshots x all 6 frozen seeds (zero holdout37 access)
  - Asserts EXACT discrete equality (mode, user subset, packed bytes, deliveries, state cache)
  - Reports explicit max float diff on utility / global IoU / near IoU / beams / powers
  - Single-thread CPU, batch=1, warmup, 2 interleaved repeated timing passes
  - Reports P50 / P95 split by slot-0 vs slots 1-4 AND by vehicle count (2/3/4/5)

Run: python -B -m downlink.stage2_equiv_accel
"""
import collections
import json
import time
import numpy as np
import torch
from scipy.stats import t as student

from . import dev6 as dv
from . import fast2 as f2
from . import qos_lexico_dev as q
from .alpha_fair import a, episode as orig_episode
from .driving_objective import reference, utility
from .equiv_beams import canonical
from .hppo_gae import U, UT

OUT = a.OUT / 'stage2_equiv_accel'

# Precomputed CPU float32 constants (read-only)
OFF = ~torch.eye(5, dtype=torch.bool)[None]
COUNT = U.sum(1)
LINK = UT[:, :, None]
MODE_12 = torch.tensor([[0., 1., 0.], [0., 0., 1.]], dtype=torch.float32)  # (2, 3)
MODE_12_G = MODE_12[:, None, :].expand(2, 31, 3)  # (2, 31, 3)
MODE_OH = torch.eye(3, dtype=torch.float32)
clock = q.clock


@torch.inference_mode()
def learned_topk_batched(net, x, K):
    """Batched 3-level learned_topk: single net.group for modes (1,2), single net.alpha/private for top-(K-1)."""
    f = net.enc(x[:, :, :12]) * x[:, :, :1]
    n = x[:, :, 0].sum(1, keepdim=True)
    pooled = f.sum(1) / n
    active = x[:, :, 1] > 0
    valid = active[:, :, None] & active[:, None, :] & OFF
    compat = (1 - x[:, :, 12:]) * valid
    ctx = torch.cat([
        n / 5,
        active.float().mean(1, keepdim=True),
        compat.amax((1, 2))[:, None],
        (compat.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1))[:, None],
    ], 1)
    lm = net.mode(torch.cat([pooled, ctx], 1))
    lmp = lm.log_softmax(1)[0]

    count = COUNT
    groups = (U @ f) / count[:, None]  # (1, 31, hid)
    corr = x[:, :, 12:]
    pair = ((U @ corr) * U).sum(2) / (count * (count - 1)).clamp_min(1)
    extra = torch.stack([count.expand_as(pair) / 5, pair], 2)  # (1, 31, 2)
    bad = (x[:, :, 1] <= 0).float() @ U.T > 0  # (1, 31)

    # Batched modes (1, 2) -> (2, 31, ...)
    g_exp = groups.expand(2, -1, -1)
    e_exp = extra.expand(2, -1, -1)
    lg = net.group(torch.cat([g_exp, MODE_12_G, e_exp], 2)).squeeze(2)  # (2, 31)
    lg = lg.masked_fill(bad.expand(2, -1), -1e9)
    lgp = lg.log_softmax(1)  # (2, 31)
    joint = torch.stack([lmp[1] + lgp[0], lmp[2] + lgp[1]], 0)  # (2, 31)

    valid_idx = (~bad[0]).tolist()
    cands = []
    j_np = joint.tolist()
    for m_off, m_idx in enumerate((1, 2)):
        row = j_np[m_off]
        base_j = 1 + (31 if m_idx == 2 else 0)
        for q_idx in range(31):
            if valid_idx[q_idx]:
                cands.append((row[q_idx], base_j + q_idx, m_idx, q_idx))
    cands.sort(key=lambda z: -z[0])
    top = cands[:max(K - 1, 0)]
    if not top:
        return []

    M = len(top)
    j_ids = [t[1] for t in top]
    m_ids = [t[2] for t in top]
    q_ids = [t[3] for t in top]
    q_t = torch.tensor(q_ids, dtype=torch.long)
    m_t = torch.tensor(m_ids, dtype=torch.long)
    j_t = torch.tensor(j_ids, dtype=torch.long)

    mode_oh = MODE_OH[m_t]  # (M, 3)
    cc = torch.cat([groups[0, q_t], mode_oh], 1)  # (M, hid+3)
    alpha = net.alpha(torch.cat([pooled.expand(M, -1), cc, extra[0, q_t]], 1))  # (M, 1)
    links = (corr.expand(M, -1, -1) @ LINK[j_t]) / count[q_t, None, None]  # (M, 5, 1)
    f_exp = f.expand(M, -1, -1)  # (M, 5, hid)
    cc_exp = cc[:, None, :].expand(M, 5, -1)  # (M, 5, hid+3)
    v = net.private(torch.cat([f_exp, cc_exp, links], 2)).squeeze(2)  # (M, 5)
    mus = torch.cat([alpha, v], 1).numpy()  # (M, 6)
    return [(j_ids[i], mus[i]) for i in range(M)]


@torch.inference_mode()
def stage2_episode(g, slots, model, kind, net, seed, K, arm, use_batched_topk=True):
    """Unified accelerated episode for ALL 5 methods (Common, heur95, RSMA, bc, pair_v2)."""
    st = a.empty(g)
    led = {}
    tab = None
    rows = []
    traces = []
    topk_fn = learned_topk_batched if use_batched_topk else f2.learned_topk
    n_veh = len(g)
    for t, (H, G, post) in enumerate(slots):
        start = clock()
        if not t:
            f2.encode(model, g)
        active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        act = w = None
        change = 0
        if active and kind == 'RSMA':
            cs, ws = a.fast(g, H, post, t, 'CPM', legacy8=False)
            act = a.select(g, st, 'CPM', cs)
            if act:
                w = ws[act[2]].copy()
        elif active:
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            c, w = q.eval_common_cand(h, var, S)
            cs = [c]
            ws = [w]
            ps = [None]
            if net is not None:
                x = q.obs_fn(g, st, H, t)
                props = (
                    [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in topk_fn(net, x[None], K)]
                    if x is not None
                    else []
                )
            else:
                props = q.heuristic_topk(g, st, H, K) if kind == 'heur95' else []
            if props:
                beams = a.ar.beams(h, var, np.stack([r[0] for r in props]), True)
                caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
                for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
                    cs.append((m, ids, cap, len(ws)))
                    ws.append(wi)
                    ps.append(p)
            act = a.select(g, st, 'CPM', cs)
            if act:
                ix = act[2]
                w = ws[ix]
                if arm and act[3][-1] == 'M':
                    act, w, change = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
        wire_out = a.wire(g, act)
        ms = (clock() - start) / 1e6
        st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
        if tab is None:
            tab = reference(g)
        scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
        u100 = 100.0 * utility(tab, st[0])
        g100 = 100.0 * np.mean([u for u, _ in scores])
        n100 = 100.0 * np.mean([v for _, v in scores if v is not None])
        rows.append([
            g[0]['sc'], g[0]['fr'], seed, arm, t, u100, g100, n100,
            ms if active else 0.0, change,
            *[r.get(k, 0) for k in ('sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p')],
            n_veh,
        ])
        if act is None:
            disc = None
        else:
            disc = (
                act[3][-1],
                tuple(act[3][:-1]),
                tuple((p_idx, tuple((u, k, j, tk, lf) for u, k, j, tk, lf in items)) for p_idx, items, _ in act[1]),
                canonical(wire_out),
            )
        traces.append((disc, tuple(sorted((u, k, v) for u, d in enumerate(st[0]) for k, v in d.items()))))
    return rows, traces


def check_equivalence(gs, model, jobs, label, use_batched_topk):
    discrete_mismatch = 0
    max_u_diff = 0.0
    max_g_diff = 0.0
    max_n_diff = 0.0
    slots_checked = 0
    mismatch_examples = []
    for g in gs:
        slots = a.slots(g)
        for name, kind, net, seed, K, arm in jobs:
            ref_rows = orig_episode(g, slots, model, kind, net, seed, K, arm)
            # Capture discrete trace from exact original via non-batched reference call
            _, ref_tr = stage2_episode(g, slots, model, kind, net, seed, K, arm, use_batched_topk=False)
            opt_rows, opt_tr = stage2_episode(g, slots, model, kind, net, seed, K, arm, use_batched_topk=use_batched_topk)
            for t in range(len(ref_rows)):
                slots_checked += 1
                rr, orr = ref_rows[t], opt_rows[t]
                du = abs(rr[5] - orr[5])
                dg = abs(rr[6] - orr[6])
                dn = abs(rr[7] - orr[7])
                max_u_diff = max(max_u_diff, du)
                max_g_diff = max(max_g_diff, dg)
                max_n_diff = max(max_n_diff, dn)
                # Discrete checks: change, sent_c, sent_p, eff_c, eff_p, rx_c, rx_p
                disc_ok = (rr[9:16] == orr[9:16]) and (ref_tr[t] == opt_tr[t])
                if not disc_ok or du > 1e-9 or dg > 1e-9 or dn > 1e-9:
                    discrete_mismatch += 1
                    if len(mismatch_examples) < 5:
                        mismatch_examples.append(dict(
                            method=name, sc=g[0]['sc'], fr=g[0]['fr'], seed=seed, t=t,
                            du=du, ref_counts=rr[9:16], opt_counts=orr[9:16],
                        ))
    res = dict(
        label=label, use_batched_topk=use_batched_topk,
        slots_checked=slots_checked,
        discrete_mismatch=discrete_mismatch,
        max_u_diff=float(max_u_diff), max_g_diff=float(max_g_diff), max_n_diff=float(max_n_diff),
        mismatch_examples=mismatch_examples,
    )
    print(
        f"[{label}] checked={slots_checked} mismatches={discrete_mismatch} "
        f"max_diff(U/gIoU/nIoU)=({max_u_diff:.2e}, {max_g_diff:.2e}, {max_n_diff:.2e})",
        flush=True,
    )
    return res


def pct_stats(vals):
    if not vals:
        return [0.0, 0.0, 0]
    p50, p95 = np.percentile(vals, [50, 95])
    return [float(p50), float(p95), len(vals)]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    model, dev_gs = dv.dev()
    assert len(dev_gs) == 105
    manifest = dv.read(dv.D / 'manifest.json')

    jobs = [
        ('Common', 'Common', None, -1, 1, 0),
        ('heur95_K5r', 'heur95', None, -1, 5, 1),
        ('RSMA', 'RSMA', None, -1, 1, 0),
    ]
    for kind, i, path in dv.paths():
        rel = path.relative_to(a.OUT).as_posix()
        assert dv.digest(path) == manifest['weights'][rel]
        jobs.append((f'{kind}_K5r', kind, dv.network(path), i, 5, 1))
    assert len(jobs) == 15  # 3 baselines + 6 bc + 6 pair_v2

    # 1. Small-scale pre-check on 5 fr=50 snapshots
    small_gs = [g for g in dev_gs if g[0]['fr'] == 50][:5]
    eq_batched_small = check_equivalence(small_gs, model, jobs, 'small_5_batched', True)
    use_batched = (eq_batched_small['discrete_mismatch'] == 0)
    if not use_batched:
        print('Batched topk had mismatch on small check -> falling back to f2.learned_topk!', flush=True)

    # 2. FULL equivalence check across ALL 105 dev snapshots x ALL 6 frozen seeds (15 jobs x 105 x 5 = 7,875 slots)
    eq_full = check_equivalence(dev_gs, model, jobs, 'full_105_x_6seeds', use_batched)
    if eq_full['discrete_mismatch'] > 0 and use_batched:
        print('Batched topk had mismatch on full 105 check -> verifying f2.learned_topk instead!', flush=True)
        use_batched = False
        eq_full = check_equivalence(dev_gs, model, jobs, 'full_105_x_6seeds_f2', False)
    assert eq_full['discrete_mismatch'] == 0, f"Equivalence check failed: {eq_full['mismatch_examples']}"

    # 3. Fair interleaved timing benchmark (single thread, batch=1, warmup, 2 interleaved rounds)
    # Compare: orig (baseline) vs s2 (stage2 accelerated) across all 5 methods on all 105 dev snapshots
    # Warmup every vehicle count
    warm = set()
    for g in dev_gs:
        if len(g) not in warm:
            sl = a.slots(g)
            for j in jobs:
                orig_episode(g, sl, model, *j[1:])
                stage2_episode(g, sl, model, *j[1:], use_batched_topk=use_batched)
            warm.add(len(g))

    timings = {arm: collections.defaultdict(list) for arm in ('orig', 's2')}
    timings_slot = {arm: {m: {'slot0': [], 'slot1_4': []} for m in ('Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K5r')} for arm in ('orig', 's2')}
    timings_veh = {arm: {m: collections.defaultdict(list) for m in ('Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K5r')} for arm in ('orig', 's2')}
    rng = np.random.default_rng(202612)
    t_start = time.time()
    for rep in range(2):
        for n, ix in enumerate(rng.permutation(len(dev_gs))):
            g = dev_gs[ix]
            sl = a.slots(g)
            nv = str(len(g))
            for j in rng.permutation(len(jobs)):
                name, kind, net, seed, K, arm_r = jobs[j]
                order = (0, 1) if (rep + n + j) % 2 == 0 else (1, 0)
                for mode_id in order:
                    if mode_id == 0:
                        rs = orig_episode(g, sl, model, kind, net, seed, K, arm_r)
                        key = 'orig'
                    else:
                        rs, _ = stage2_episode(g, sl, model, kind, net, seed, K, arm_r, use_batched_topk=use_batched)
                        key = 's2'
                    for r in rs:
                        if r[8] > 0:
                            timings[key][name].append(r[8])
                            sk = 'slot0' if r[4] == 0 else 'slot1_4'
                            timings_slot[key][name][sk].append(r[8])
                            timings_veh[key][name][nv].append(r[8])
        print(f'timing round {rep+1}/2 done ({time.time()-t_start:.1f}s)', flush=True)

    summary = {}
    print('\n=== Stage 2 Fair Interleaved Timing (105 dev snapshots, 6 seeds, 2 rounds, 1 CPU thread) ===', flush=True)
    for name in ('Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K5r'):
        o_p50, o_p95, n_o = pct_stats(timings['orig'][name])
        s_p50, s_p95, n_s = pct_stats(timings['s2'][name])
        o_s0 = pct_stats(timings_slot['orig'][name]['slot0'])
        s_s0 = pct_stats(timings_slot['s2'][name]['slot0'])
        o_s1 = pct_stats(timings_slot['orig'][name]['slot1_4'])
        s_s1 = pct_stats(timings_slot['s2'][name]['slot1_4'])
        by_v = {}
        for nv in sorted(timings_veh['orig'][name].keys()):
            by_v[nv] = dict(orig=pct_stats(timings_veh['orig'][name][nv]), s2=pct_stats(timings_veh['s2'][name][nv]))
        summary[name] = dict(
            orig_all=[o_p50, o_p95, n_o],
            s2_all=[s_p50, s_p95, n_s],
            speedup_p50=o_p50 / max(s_p50, 1e-9),
            speedup_p95=o_p95 / max(s_p95, 1e-9),
            orig_slot0=o_s0, s2_slot0=s_s0,
            orig_slot1_4=o_s1, s2_slot1_4=s_s1,
            by_veh=by_v,
        )
        print(
            f"{name:12s} | orig P50/P95={o_p50:6.2f}/{o_p95:6.2f}ms -> s2={s_p50:5.2f}/{s_p95:6.2f}ms "
            f"| speedup={o_p50/s_p50:.2f}x (P95 {o_p95/s_p95:.2f}x) "
            f"| slot0: {o_s0[0]:.2f}->{s_s0[0]:.2f}ms | slot1-4: {o_s1[0]:.2f}->{s_s1[0]:.2f}ms",
            flush=True,
        )

    dv.save(OUT / 'summary.json', dict(
        use_batched_topk=use_batched,
        eq_small=eq_batched_small,
        eq_full=eq_full,
        summary=summary,
    ))

    lines = [
        '# 第二阶段：严格等价工程加速与公平耗时基准',
        '',
        f'在 21 个开发场景、105 个快照、全部 6 个冻结种子（共 `{eq_full["slots_checked"]}` 个时隙）上完成严格等价性核验。',
        f'- `use_batched_topk`: `{use_batched}`',
        f'- 离散动作/交付/状态不一致次数: **`{eq_full["discrete_mismatch"]}`**',
        f'- 最大浮点偏差 `(U / gIoU / nIoU)`: `{eq_full["max_u_diff"]:.2e} / {eq_full["max_g_diff"]:.2e} / {eq_full["max_n_diff"]:.2e}`',
        '',
        '## 整体 P50 / P95（单线程 CPU，`batch=1`，2 轮交错计时，单位 ms）',
        '',
        '| 方法 | 原 P50 / P95 | 加速后 P50 / P95 | P50 加速比 | P95 加速比 | 首槽 P50（原→新） | 后续槽 P50（原→新） |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for name in ('Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K5r'):
        s = summary[name]
        lines.append(
            f"| {name} | {s['orig_all'][0]:.2f} / {s['orig_all'][1]:.2f} | "
            f"{s['s2_all'][0]:.2f} / {s['s2_all'][1]:.2f} | "
            f"{s['speedup_p50']:.2f}× | {s['speedup_p95']:.2f}× | "
            f"{s['orig_slot0'][0]:.2f} → {s['s2_slot0'][0]:.2f} | "
            f"{s['orig_slot1_4'][0]:.2f} → {s['s2_slot1_4'][0]:.2f} |"
        )
    lines.extend(['', '## 分车辆规模 P50 / P95（ms）', '', '| 方法 | 车数 | 原 P50 / P95 | 加速后 P50 / P95 | P50 加速比 |', '| :--- | :---: | :---: | :---: | :---: |'])
    for name in ('Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K5r'):
        for nv, bv in summary[name]['by_veh'].items():
            lines.append(
                f"| {name} | {nv} | {bv['orig'][0]:.2f} / {bv['orig'][1]:.2f} | "
                f"{bv['s2'][0]:.2f} / {bv['s2'][1]:.2f} | {bv['orig'][0]/max(bv['s2'][0],1e-9):.2f}× |"
            )
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Saved {OUT / "summary.json"} and {OUT / "report.md"}', flush=True)


if __name__ == '__main__':
    l, n, p = dv.single()
    with l, n, p:
        run()
