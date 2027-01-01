"""Zero-retrain PPO Candidate Quality Offline Audit on DEV (21 scenes / 105 snapshots x 6 paired seeds).

Answers GPT's 5 diagnostic questions strictly on DEV (zero holdout37, zero retraining, zero edits to weights/physics):
  1. On identical states (from BC's orig rollout), compare BC vs PPO (pair_v2) across:
       - nonC1_raw : #1 non-Common candidate only (no Common competition, no refine) [training-like]
       - K2_no_ref : 1 non-Common + Common (no refine)
       - K2_ref    : 1 non-Common + Common + refine [deployed K2r]
       - K5_no_ref : 4 non-Common + Common (no refine)
       - K5_ref    : 4 non-Common + Common + refine [deployed K5r]
     Measures both online predicted gain AND post-hoc realized single-slot driving utility (diagnostic only),
     plus Top-K recall against the best realized utility inside (BC Top-4 U PPO Top-4 U Common).
  2. Decomposes PPO vs BC differences into user subset (j) vs initial power logits (z) via:
       - mode match rate, exact Top-1 j match rate, Top-4 j-set Jaccard overlap
       - exact cross-swap at nonC1_raw and K2_no_ref:
           BC(j)+BC(z), PPO(j)+BC(z), BC(j)+PPO(z), PPO(j)+PPO(z)
         computing each network's exact z conditioned on any given j.
  3. Quantifies how deterministic selection, Common competition, and refine() amplify or erase PPO - BC.
  4. Reports refine() trigger & change rates for BC vs PPO.
  5. Reports actual 5-slot rollout per-slot (t=0..4) and 5-slot mean PPO - BC for K2r and K5r with
     21-scene paired 95% CI (t-interval, df=20), W/T/L counts, and top-3 scene contribution share.

Run: python -B -m downlink.ppo_cand_audit
"""
import collections
from copy import deepcopy
import numpy as np
import torch
from scipy.stats import t as student

from . import dev6 as dv
from . import fast2 as f2
from . import qos_lexico_dev as q
from .alpha_fair import a
from .driving_objective import reference, utility
from .hppo_gae import U
from .stage2_equiv_accel import COUNT, LINK, MODE_OH, OFF, learned_topk_batched

OUT = a.OUT / 'ppo_cand_audit'


@torch.inference_mode()
def z_for_j(net, x, j_id):
    """Compute network's exact deterministic power logit vector z (len 6) conditioned on a specific j_id (1..62)."""
    f = net.enc(x[:, :, :12]) * x[:, :, :1]
    n = x[:, :, 0].sum(1, keepdim=True)
    pooled = f.sum(1) / n
    corr = x[:, :, 12:]
    groups = (U @ f) / COUNT[:, None]
    pair = ((U @ corr) * U).sum(2) / (COUNT * (COUNT - 1)).clamp_min(1)
    extra = torch.stack([COUNT.expand_as(pair) / 5, pair], 2)

    m_idx = 2 if j_id > 31 else 1
    q_idx = (j_id - 32) if j_id > 31 else (j_id - 1)
    q_t = torch.tensor([q_idx], dtype=torch.long)
    m_t = torch.tensor([m_idx], dtype=torch.long)
    j_t = torch.tensor([j_id], dtype=torch.long)

    mode_oh = MODE_OH[m_t]
    cc = torch.cat([groups[0, q_t], mode_oh], 1)
    alpha = net.alpha(torch.cat([pooled, cc, extra[0, q_t]], 1))
    links = (corr @ LINK[j_t]) / COUNT[q_t, None, None]
    v = net.private(torch.cat([f, cc[:, None, :].expand(1, 5, -1), links], 2)).squeeze(2)
    return torch.cat([alpha, v], 1)[0].numpy()


def eval_stage(g, st, G, tab, h, var, S, c_common, w_common, props, allow_common, do_refine):
    """Evaluate a candidate list deterministically and return (pred_gain, realized_U, refined_triggered, refined_changed, chosen_mode)."""
    cs = [c_common] if allow_common else []
    ws = [w_common] if allow_common else []
    ps = [None] if allow_common else []
    if props:
        beams = a.ar.beams(h, var, np.stack([r[0] for r in props]), True)
        caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
        for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
            cs.append((m, ids, cap, len(ws)))
            ws.append(wi)
            ps.append(p)
    if not cs:
        return 0.0, 100.0 * utility(tab, st[0]), 0, 0, 'NONE'
    act = a.select(g, st, 'CPM', cs)
    if act is None:
        return 0.0, 100.0 * utility(tab, st[0]), 0, 0, 'NONE'
    ix = act[2]
    w = ws[ix]
    trig = ch = 0
    if do_refine and act[3][-1] == 'M':
        trig = 1
        act, w, ch = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
    pred_gain = float(act[0][0])
    st_after, _, _ = a.apply(deepcopy(st), {}, act, 'CPM', w, G, 0)
    real_u = float(100.0 * utility(tab, st_after[0]))
    return pred_gain, real_u, trig, int(ch), act[3][-1]


def eval_single_jz(g, st, G, tab, h, var, S, j_id, z_vec, n_veh):
    p, ids = q.power(j_id, z_vec, n_veh)
    m = 'M' if j_id > 31 else 'P'
    beams = a.ar.beams(h, var, p[None], True)
    cap = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
    act = a.select(g, st, 'CPM', [(m, ids, cap[0], 0)])
    if act is None:
        return 0.0, 100.0 * utility(tab, st[0]), 0
    st_after, _, _ = a.apply(deepcopy(st), {}, act, 'CPM', beams[0], G, 0)
    return float(act[0][0]), float(100.0 * utility(tab, st_after[0])), 1


def paired_ci(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    m = float(d.mean())
    hw = float(student.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    wtl = [int(np.sum(d > 1e-9)), int(np.sum(np.abs(d) <= 1e-9)), int(np.sum(d < -1e-9))]
    return dict(mean=m, lo=m - hw, hi=m + hw, wtl=wtl)


@torch.inference_mode()
def rollout_orig(g, slots, model, net, K, arm, seed, sc_id):
    """Clean 5-slot orig rollout returning per-slot driving utility (len 5)."""
    st = a.empty(g)
    led = {}
    f2.encode(model, g)
    tab = reference(g)
    n_veh = len(g)
    u_slots = []
    for t, (H, G, post) in enumerate(slots):
        active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        act = w = None
        if active:
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            c, w = q.eval_common_cand(h, var, S)
            cs = [c]; ws = [w]; ps = [None]
            x = q.obs_fn(g, st, H, t)
            props = (
                [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in learned_topk_batched(net, x[None], K)]
                if x is not None else []
            )
            if props:
                beams = a.ar.beams(h, var, np.stack([r[0] for r in props]), True)
                caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
                for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
                    cs.append((m, ids, cap, len(ws)))
                    ws.append(wi)
                    ps.append(p)
            act = a.select(g, st, 'CPM', cs)
            if act:
                ix = act[2]; w = ws[ix]
                if arm and act[3][-1] == 'M':
                    act, w, _ = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
        st, led, _ = a.apply(st, led, act, 'CPM', w, G, t)
        u_slots.append(float(100.0 * utility(tab, st[0])))
    return u_slots


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    model, dev_gs = dv.dev()
    manifest = dv.read(dv.D / 'manifest.json')
    by_kind = {'bc': {}, 'pair_v2': {}}
    for kind, i, path in dv.paths():
        rel = path.relative_to(a.OUT).as_posix()
        assert dv.digest(path) == manifest['weights'][rel]
        by_kind[kind][i] = dv.network(path)
    seeds = sorted(by_kind['bc'].keys())
    assert seeds == sorted(by_kind['pair_v2'].keys()) == [0, 1, 2, 3, 4, 5]

    stages = ('nonC1_raw', 'K2_no_ref', 'K2_ref', 'K5_no_ref', 'K5_ref')
    # Per-state records for Q1-Q4 (identical states from BC orig K5r rollout)
    stage_diff_u = {s: collections.defaultdict(list) for s in stages}
    stage_diff_g = {s: collections.defaultdict(list) for s in stages}
    stage_vals_bc = {s: [] for s in stages}
    stage_vals_ppo = {s: [] for s in stages}
    stage_pred_bc = {s: [] for s in stages}
    stage_pred_ppo = {s: [] for s in stages}
    ref_stats = {'bc': [0, 0], 'ppo': [0, 0]}  # [trig, chg]
    recall_union = {s: {'bc': [], 'ppo': []} for s in ('nonC1_raw', 'K2_no_ref', 'K5_no_ref')}

    # Q2 stats
    top1_j_match = []
    top1_mode_match = []
    top4_j_jaccard = []
    swap_keys = ('BCj_BCz', 'PPOj_BCz', 'BCj_PPOz', 'PPOj_PPOz')
    swap_u = {k: [] for k in swap_keys}
    swap_g = {k: [] for k in swap_keys}
    swap_feas = {k: [] for k in swap_keys}
    swap_u_when_diff_j = {k: [] for k in swap_keys}
    swap_u_when_same_j = {k: [] for k in swap_keys}

    # Q1-Q4 state loop (per scene aggregation for paired CI)
    n_states = 0
    for g_idx, g in enumerate(dev_gs):
        sc_id = int(g[0]['sc'])
        slots = a.slots(g)
        f2.encode(model, g)
        tab = reference(g)
        n_veh = len(g)
        for seed in seeds:
            nb = by_kind['bc'][seed]
            np_net = by_kind['pair_v2'][seed]
            st = a.empty(g)
            led = {}
            for t, (H, G, post) in enumerate(slots):
                active = any(
                    o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
                    for s, d in zip(g, st[0])
                    for k, o in s['o'].items()
                    for j in (1, 2)
                    if j > d.get(k, 0)
                )
                act = w = None
                if active:
                    h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
                    c_com, w_com = q.eval_common_cand(h, var, S)
                    x = q.obs_fn(g, st, H, t)
                    if x is not None:
                        n_states += 1
                        x_t = x[None]
                        bc_tk = learned_topk_batched(nb, x_t, 5)   # up to 4 non-Common
                        pp_tk = learned_topk_batched(np_net, x_t, 5)
                        bc_props = [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in bc_tk]
                        pp_props = [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in pp_tk]

                        # Q2 overlap
                        jb1, zb1 = bc_tk[0]
                        jp1, zp1 = pp_tk[0]
                        same_j = (jb1 == jp1)
                        top1_j_match.append(int(same_j))
                        top1_mode_match.append(int((jb1 > 31) == (jp1 > 31)))
                        sb = {j for j, _ in bc_tk}
                        sp = {j for j, _ in pp_tk}
                        top4_j_jaccard.append(len(sb & sp) / max(len(sb | sp), 1))

                        # Q2 exact cross-swap
                        zb_on_jp = zb1 if same_j else z_for_j(nb, x_t, jp1)
                        zp_on_jb = zp1 if same_j else z_for_j(np_net, x_t, jb1)
                        for key, jj, zz in (
                            ('BCj_BCz', jb1, zb1),
                            ('PPOj_BCz', jp1, zb_on_jp),
                            ('BCj_PPOz', jb1, zp_on_jb),
                            ('PPOj_PPOz', jp1, zp1),
                        ):
                            sg, su, feas = eval_single_jz(g, st, G, tab, h, var, S, jj, zz, n_veh)
                            swap_g[key].append(sg)
                            swap_u[key].append(su)
                            swap_feas[key].append(feas)
                            (swap_u_when_same_j if same_j else swap_u_when_diff_j)[key].append(su)

                        # Post-hoc best realized U inside union (BC Top-4 U PPO Top-4 U Common)
                        u_union = []
                        _, u_com, _, _, _ = eval_stage(g, st, G, tab, h, var, S, c_com, w_com, [], True, False)
                        u_union.append(u_com)
                        for prop in bc_props + pp_props:
                            _, u_p, _, _, _ = eval_stage(g, st, G, tab, h, var, S, c_com, w_com, [prop], False, False)
                            u_union.append(u_p)
                        best_union = max(u_union)

                        # Evaluate all 5 stages for BC vs PPO
                        for stg, k_take, allow_c, do_ref in (
                            ('nonC1_raw', 1, False, False),
                            ('K2_no_ref', 1, True, False),
                            ('K2_ref', 1, True, True),
                            ('K5_no_ref', 4, True, False),
                            ('K5_ref', 4, True, True),
                        ):
                            gb, ub, tb, cb, _ = eval_stage(g, st, G, tab, h, var, S, c_com, w_com, bc_props[:k_take], allow_c, do_ref)
                            gp, up, tp, cp, _ = eval_stage(g, st, G, tab, h, var, S, c_com, w_com, pp_props[:k_take], allow_c, do_ref)
                            stage_vals_bc[stg].append(ub)
                            stage_vals_ppo[stg].append(up)
                            stage_pred_bc[stg].append(gb)
                            stage_pred_ppo[stg].append(gp)
                            stage_diff_u[stg][sc_id].append(up - ub)
                            stage_diff_g[stg][sc_id].append(gp - gb)
                            if stg == 'K5_ref':
                                ref_stats['bc'][0] += tb; ref_stats['bc'][1] += cb
                                ref_stats['ppo'][0] += tp; ref_stats['ppo'][1] += cp
                            if stg in recall_union:
                                recall_union[stg]['bc'].append(int(ub >= best_union - 1e-9))
                                recall_union[stg]['ppo'].append(int(up >= best_union - 1e-9))

                        # Step BC K5r trajectory forward so next slot stays paired
                        cs = [c_com]; ws = [w_com]; ps = [None]
                        beams = a.ar.beams(h, var, np.stack([r[0] for r in bc_props]), True)
                        caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
                        for (p, ids, m), wi, cap in zip(bc_props, beams, caps, strict=True):
                            cs.append((m, ids, cap, len(ws)))
                            ws.append(wi)
                            ps.append(p)
                        act = a.select(g, st, 'CPM', cs)
                        if act:
                            ix = act[2]; w = ws[ix]
                            if act[3][-1] == 'M':
                                act, w, _ = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
                    else:
                        act = a.select(g, st, 'CPM', [c_com])
                        if act:
                            w = w_com
                st, led, _ = a.apply(st, led, act, 'CPM', w, G, t)
        if (g_idx + 1) % 35 == 0 or (g_idx + 1) == len(dev_gs):
            print(f'audited states: {g_idx+1}/{len(dev_gs)} snapshots (n_states={n_states})', flush=True)

    # Q5: Actual 5-slot rollout per-slot PPO - BC (21 scenes, 6 seeds)
    rollout_diff = {k: {t: collections.defaultdict(list) for t in range(5)} for k in ('K2r', 'K5r')}
    rollout_diff_mean5 = {k: collections.defaultdict(list) for k in ('K2r', 'K5r')}
    for g in dev_gs:
        sc_id = int(g[0]['sc'])
        slots = a.slots(g)
        for seed in seeds:
            for k_label, K in (('K2r', 2), ('K5r', 5)):
                ub = rollout_orig(g, slots, model, by_kind['bc'][seed], K, 1, seed, sc_id)
                up = rollout_orig(g, slots, model, by_kind['pair_v2'][seed], K, 1, seed, sc_id)
                for t in range(5):
                    rollout_diff[k_label][t][sc_id].append(up[t] - ub[t])
                rollout_diff_mean5[k_label][sc_id].append(float(np.mean(up) - np.mean(ub)))

    scenes = sorted({int(g[0]['sc']) for g in dev_gs})
    assert len(scenes) == 21

    # Aggregate results
    stage_summary = {}
    for stg in stages:
        sc_du = [float(np.mean(stage_diff_u[stg][sc])) for sc in scenes]
        sc_dg = [float(np.mean(stage_diff_g[stg][sc])) for sc in scenes]
        stage_summary[stg] = dict(
            bc_u=float(np.mean(stage_vals_bc[stg])),
            ppo_u=float(np.mean(stage_vals_ppo[stg])),
            diff_u=paired_ci(sc_du),
            bc_gain=float(np.mean(stage_pred_bc[stg])),
            ppo_gain=float(np.mean(stage_pred_ppo[stg])),
            diff_gain=paired_ci(sc_dg),
            recall_bc=float(100.0 * np.mean(recall_union[stg]['bc'])) if stg in recall_union else None,
            recall_ppo=float(100.0 * np.mean(recall_union[stg]['ppo'])) if stg in recall_union else None,
        )

    swap_summary = {
        k: dict(
            u=float(np.mean(swap_u[k])),
            gain=float(np.mean(swap_g[k])),
            feas_pct=float(100.0 * np.mean(swap_feas[k])),
            u_diff_j=float(np.mean(swap_u_when_diff_j[k])) if swap_u_when_diff_j[k] else None,
            u_same_j=float(np.mean(swap_u_when_same_j[k])) if swap_u_when_same_j[k] else None,
        )
        for k in swap_keys
    }

    q5_summary = {}
    for k_label in ('K2r', 'K5r'):
        per_t = {}
        for t in range(5):
            sc_vals = [float(np.mean(rollout_diff[k_label][t][sc])) for sc in scenes]
            per_t[str(t)] = paired_ci(sc_vals)
        sc_m5 = [float(np.mean(rollout_diff_mean5[k_label][sc])) for sc in scenes]
        top3 = sorted([(sc, float(np.mean(rollout_diff_mean5[k_label][sc]))) for sc in scenes], key=lambda z: -z[1])[:3]
        bot3 = sorted([(sc, float(np.mean(rollout_diff_mean5[k_label][sc]))) for sc in scenes], key=lambda z: z[1])[:3]
        q5_summary[k_label] = dict(per_slot=per_t, mean5=paired_ci(sc_m5), top3_scenes=top3, bot3_scenes=bot3)

    summary = dict(
        n_dev_scenes=len(scenes),
        n_dev_snapshots=len(dev_gs),
        n_seeds=len(seeds),
        n_states_audited=n_states,
        overlap=dict(
            top1_j_match_pct=float(100.0 * np.mean(top1_j_match)),
            top1_mode_match_pct=float(100.0 * np.mean(top1_mode_match)),
            top4_j_jaccard_pct=float(100.0 * np.mean(top4_j_jaccard)),
            n_diff_j=len(swap_u_when_diff_j['BCj_BCz']),
            n_same_j=len(swap_u_when_same_j['BCj_BCz']),
        ),
        refine=dict(
            bc_trig=ref_stats['bc'][0], bc_chg=ref_stats['bc'][1],
            bc_chg_pct=float(100.0 * ref_stats['bc'][1] / max(ref_stats['bc'][0], 1)),
            ppo_trig=ref_stats['ppo'][0], ppo_chg=ref_stats['ppo'][1],
            ppo_chg_pct=float(100.0 * ref_stats['ppo'][1] / max(ref_stats['ppo'][0], 1)),
        ),
        stages=stage_summary,
        cross_swap=swap_summary,
        rollout_q5=q5_summary,
    )
    dv.save(OUT / 'summary.json', summary)

    # Write clean UTF-8 report directly from Python
    ov = summary['overlap']
    rf = summary['refine']
    lines = [
        '# 零重训 PPO 候选质量离线审计（开发集 21 场景 / 105 快照 × 6 冻结配对种子）',
        '',
        f'- 同状态样本数：`{n_states}` 个活跃决策状态（全部取自 BC `orig` 轨迹，零重训、未触碰 37 个留出场景）。',
        '- 注：单步真实驾驶效用 `U` 仅作事后诊断指标，实际部署仍仅依赖在线预测收益。',
        '',
        '## 1. 训练–部署各环节对比（Q1 / Q3 / Q4）',
        '',
        '| 环节 | BC 事后 `U` | PPO 事后 `U` | `PPO - BC` 事后 `U` [95% CI, W/T/L] | `PPO - BC` 预测增益 | 联合最优召回 BC / PPO |',
        '| :--- | :---: | :---: | :---: | :---: | :---: |',
    ]
    for stg in stages:
        s = stage_summary[stg]
        du = s['diff_u']; dg = s['diff_gain']
        rec = f"{s['recall_bc']:.2f}% / {s['recall_ppo']:.2f}%" if s['recall_bc'] is not None else '—'
        lines.append(
            f"| `{stg}` | {s['bc_u']:.4f} | {s['ppo_u']:.4f} | "
            f"{du['mean']:+.4f} [{du['lo']:+.4f}, {du['hi']:+.4f}] {du['wtl'][0]}/{du['wtl'][1]}/{du['wtl'][2]} | "
            f"{dg['mean']:+.4f} | {rec} |"
        )
    lines.extend([
        '',
        f"- `refine()` 触发/修改次数（`K5_ref`）：BC `{rf['bc_trig']} / {rf['bc_chg']}`（修改率 `{rf['bc_chg_pct']:.2f}%`），PPO `{rf['ppo_trig']} / {rf['ppo_chg']}`（修改率 `{rf['ppo_chg_pct']:.2f}%`）。",
        '',
        '## 2. 用户子集 `j` 与初始功率 `z` 拆解（Q2）',
        '',
        f"- Top-1 子集 `j` 一致率：**`{ov['top1_j_match_pct']:.2f}%`**（相同 `{ov['n_same_j']}`，不同 `{ov['n_diff_j']}`）。",
        f"- Top-1 模式（P/M）一致率：**`{ov['top1_mode_match_pct']:.2f}%`**；Top-4 子集 `j` 平均 Jaccard 重合度：**`{ov['top4_j_jaccard_pct']:.2f}%`**。",
        '',
        '| 交叉组合（单候选无 Common/refine） | 全部状态 `U` | 预测增益 | 可行率 | `j` 不同时 `U` | `j` 相同时 `U` |',
        '| :--- | :---: | :---: | :---: | :---: | :---: |',
    ])
    for k in swap_keys:
        sw = swap_summary[k]
        ud = f"{sw['u_diff_j']:.4f}" if sw['u_diff_j'] is not None else '—'
        us = f"{sw['u_same_j']:.4f}" if sw['u_same_j'] is not None else '—'
        lines.append(f"| `{k}` | {sw['u']:.4f} | {sw['gain']:.4f} | {sw['feas_pct']:.2f}% | {ud} | {us} |")
    lines.extend([
        '',
        '## 3. 真实五槽轨迹逐槽 `PPO - BC`（Q5，21 场景配对 95% CI）',
        '',
        '| 时隙 | `K2r: PPO - BC` [95% CI, W/T/L] | `K5r: PPO - BC` [95% CI, W/T/L] |',
        '| :--- | :---: | :---: |',
    ])
    for t in range(5):
        c2 = q5_summary['K2r']['per_slot'][str(t)]
        c5 = q5_summary['K5r']['per_slot'][str(t)]
        lines.append(
            f"| 第 {t+1} 槽 | {c2['mean']:+.5f} [{c2['lo']:+.5f}, {c2['hi']:+.5f}] {c2['wtl'][0]}/{c2['wtl'][1]}/{c2['wtl'][2]} | "
            f"{c5['mean']:+.5f} [{c5['lo']:+.5f}, {c5['hi']:+.5f}] {c5['wtl'][0]}/{c5['wtl'][1]}/{c5['wtl'][2]} |"
        )
    m2 = q5_summary['K2r']['mean5']; m5 = q5_summary['K5r']['mean5']
    lines.append(
        f"| **五槽均值** | **{m2['mean']:+.5f}** [{m2['lo']:+.5f}, {m2['hi']:+.5f}] {m2['wtl'][0]}/{m2['wtl'][1]}/{m2['wtl'][2]} | "
        f"**{m5['mean']:+.5f}** [{m5['lo']:+.5f}, {m5['hi']:+.5f}] {m5['wtl'][0]}/{m5['wtl'][1]}/{m5['wtl'][2]} |"
    )
    lines.extend([
        '',
        f"- `K5r` 五槽差值前 3 场景：`{[(sc, round(v, 4)) for sc, v in q5_summary['K5r']['top3_scenes']]}`",
        f"- `K5r` 五槽差值后 3 场景：`{[(sc, round(v, 4)) for sc, v in q5_summary['K5r']['bot3_scenes']]}`",
        '',
    ])
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    print(f'\nSaved {OUT / "summary.json"} and {OUT / "report.md"}', flush=True)


if __name__ == '__main__':
    l, n, p = dv.single()
    with l, n, p:
        run()
