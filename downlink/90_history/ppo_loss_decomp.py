"""Zero-retrain exact loss decomposition of BC & PPO on DEV (21 scenes / 105 snapshots x 6 paired seeds).

Fixes GPT's finding on ppo_cand_audit.py lines 282-283 (where recall_union measured online final-action
hit rate rather than true candidate-set recall).

For each of the exact same 3,027 active decision states from BC's orig K5r rollout (zero retraining,
zero holdout37 access, zero changes to weights/physics/deploy logic):

Primary decomposition on unified candidate pool WITHOUT power refinement (K5_no_ref: Top-4 non-Common + Common):
  - U_union* : max realized driving utility across (BC Top-4 U PPO Top-4 U Common)
               [finite candidate-set post-hoc reference value, NOT global theoretical upper bound]
  - U_set*   : max realized driving utility across method's OWN set (Top-4 non-Common + Common)
  - U_online : realized driving utility of the action selected by online predictor score (a.select)

  L_gen = U_union* - U_set*    (generation loss: missing a better candidate in own set)
  L_sel = U_set*   - U_online  (selection loss: better candidate exists in own set, selector missed it)
  L_tot = U_union* - U_online  = L_gen + L_sel

Also reports:
  - True candidate-set recall, online final-action hit rate, and own-set selection hit rate
  - Near-optimal coverage at eps in (1e-9, 1e-4, 1e-3, 1e-2)
  - Paired PPO - BC differences (21-scene paired 95% CI, W/T/L)
  - Breakdowns by slot (0..4), vehicle count (2..5), seed (0..5), and scene (21 scenes)
  - Separate K2_no_ref check and refine() effect report (K5_ref vs K5_no_ref)

Run: python -B -m downlink.ppo_loss_decomp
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
from .stage2_equiv_accel import learned_topk_batched

OUT = a.OUT / 'ppo_loss_decomp'
EPS_LIST = (1e-9, 1e-4, 1e-3, 1e-2)


def eval_cand_u(g, st, G, tab, h, var, S, c_common, w_common, prop, do_refine):
    """Evaluate one candidate (prop=None means Common) and return (realized_U, pred_gain, trig, chg)."""
    if prop is None:
        act = a.select(g, st, 'CPM', [c_common])
        if act is None:
            return float(100.0 * utility(tab, st[0])), 0.0, 0, 0
        st_after, _, _ = a.apply(deepcopy(st), {}, act, 'CPM', w_common, G, 0)
        return float(100.0 * utility(tab, st_after[0])), float(act[0][0]), 0, 0
    p, ids, m = prop
    beams = a.ar.beams(h, var, p[None], True)
    cap = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
    act = a.select(g, st, 'CPM', [(m, ids, cap[0], 0)])
    if act is None:
        return float(100.0 * utility(tab, st[0])), 0.0, 0, 0
    w = beams[0]
    trig = ch = 0
    if do_refine and act[3][-1] == 'M':
        trig = 1
        act, w, ch = q.refine(g, st, h, var, S, p, ids, act, w)
    st_after, _, _ = a.apply(deepcopy(st), {}, act, 'CPM', w, G, 0)
    return float(100.0 * utility(tab, st_after[0])), float(act[0][0]), trig, int(ch)


def eval_online_u(g, st, G, tab, h, var, S, c_common, w_common, props, do_refine):
    """Evaluate online deployed selection across [Common] + props, returning (realized_U, pred_gain, mode, trig, chg)."""
    cs = [c_common]
    ws = [w_common]
    ps = [None]
    if props:
        beams = a.ar.beams(h, var, np.stack([r[0] for r in props]), True)
        caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
        for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
            cs.append((m, ids, cap, len(ws)))
            ws.append(wi)
            ps.append(p)
    act = a.select(g, st, 'CPM', cs)
    if act is None:
        return float(100.0 * utility(tab, st[0])), 0.0, 'NONE', 0, 0
    ix = act[2]
    w = ws[ix]
    trig = ch = 0
    if do_refine and act[3][-1] == 'M':
        trig = 1
        act, w, ch = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
    st_after, _, _ = a.apply(deepcopy(st), {}, act, 'CPM', w, G, 0)
    return float(100.0 * utility(tab, st_after[0])), float(act[0][0]), act[3][-1], trig, int(ch)


def paired_ci(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    m = float(d.mean())
    hw = float(student.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    wtl = [int(np.sum(d > 1e-9)), int(np.sum(np.abs(d) <= 1e-9)), int(np.sum(d < -1e-9))]
    return dict(mean=m, lo=m - hw, hi=m + hw, wtl=wtl)


def summarize_records(recs, key_prefix=''):
    """Aggregate list of dicts for one method (u_union, u_set, u_on)."""
    uu = np.array([r[f'{key_prefix}u_union'] for r in recs], dtype=np.float64)
    us = np.array([r[f'{key_prefix}u_set'] for r in recs], dtype=np.float64)
    uo = np.array([r[f'{key_prefix}u_on'] for r in recs], dtype=np.float64)
    lg = np.maximum(uu - us, 0.0)
    ls = np.maximum(us - uo, 0.0)
    lt = np.maximum(uu - uo, 0.0)
    lg_m, ls_m, lt_m = float(lg.mean()), float(ls.mean()), float(lt.mean())
    gen_share = float(100.0 * lg_m / lt_m) if lt_m > 1e-12 else 0.0
    sel_share = float(100.0 * ls_m / lt_m) if lt_m > 1e-12 else 0.0

    cov = {}
    for eps in EPS_LIST:
        e_key = f'{eps:g}'
        cov[e_key] = dict(
            true_recall_pct=float(100.0 * np.mean(us >= uu - eps)),
            online_hit_pct=float(100.0 * np.mean(uo >= uu - eps)),
            own_sel_hit_pct=float(100.0 * np.mean(uo >= us - eps)),
        )

    def mut_excl(eps):
        g_pos = lg > eps
        s_pos = ls > eps
        return dict(
            both_zero_pct=float(100.0 * np.mean((~g_pos) & (~s_pos))),
            gen_only_pct=float(100.0 * np.mean(g_pos & (~s_pos))),
            sel_only_pct=float(100.0 * np.mean((~g_pos) & s_pos)),
            both_pos_pct=float(100.0 * np.mean(g_pos & s_pos)),
            gen_cond_mean=float(lg[g_pos].mean()) if g_pos.any() else 0.0,
            sel_cond_mean=float(ls[s_pos].mean()) if s_pos.any() else 0.0,
            gen_pos_n=int(g_pos.sum()),
            sel_pos_n=int(s_pos.sum()),
        )

    return dict(
        n=len(recs),
        u_union=float(uu.mean()),
        u_set=float(us.mean()),
        u_online=float(uo.mean()),
        l_gen=lg_m,
        l_sel=ls_m,
        l_tot=lt_m,
        gen_share_pct=gen_share,
        sel_share_pct=sel_share,
        coverage=cov,
        state_mix_1e9=mut_excl(1e-9),
        state_mix_1e4=mut_excl(1e-4),
    )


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

    recs = []  # one dict per active decision state
    n_states = 0
    for g_idx, g in enumerate(dev_gs):
        sc_id = int(g[0]['sc'])
        n_veh = len(g)
        slots = a.slots(g)
        f2.encode(model, g)
        tab = reference(g)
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
                        bc_tk = learned_topk_batched(nb, x_t, 5)
                        pp_tk = learned_topk_batched(np_net, x_t, 5)
                        bc_props = [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in bc_tk]
                        pp_props = [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in pp_tk]

                        # Individual candidate realized U (no refine)
                        u_com, _, _, _ = eval_cand_u(g, st, G, tab, h, var, S, c_com, w_com, None, False)
                        u_bc = [eval_cand_u(g, st, G, tab, h, var, S, c_com, w_com, p, False)[0] for p in bc_props]
                        u_pp = [eval_cand_u(g, st, G, tab, h, var, S, c_com, w_com, p, False)[0] for p in pp_props]

                        # Individual candidate realized U (with refine, separate report)
                        u_bc_r = [eval_cand_u(g, st, G, tab, h, var, S, c_com, w_com, p, True)[0] for p in bc_props]
                        u_pp_r = [eval_cand_u(g, st, G, tab, h, var, S, c_com, w_com, p, True)[0] for p in pp_props]

                        # K5_no_ref
                        uu_k5 = max([u_com] + u_bc + u_pp)
                        us_bc_k5 = max([u_com] + u_bc)
                        us_pp_k5 = max([u_com] + u_pp)
                        uo_bc_k5, _, _, _, _ = eval_online_u(g, st, G, tab, h, var, S, c_com, w_com, bc_props, False)
                        uo_pp_k5, _, _, _, _ = eval_online_u(g, st, G, tab, h, var, S, c_com, w_com, pp_props, False)

                        # K2_no_ref (Top-1 non-Common + Common)
                        uu_k2 = max([u_com, u_bc[0], u_pp[0]])
                        us_bc_k2 = max([u_com, u_bc[0]])
                        us_pp_k2 = max([u_com, u_pp[0]])
                        uo_bc_k2, _, _, _, _ = eval_online_u(g, st, G, tab, h, var, S, c_com, w_com, bc_props[:1], False)
                        uo_pp_k2, _, _, _, _ = eval_online_u(g, st, G, tab, h, var, S, c_com, w_com, pp_props[:1], False)

                        # K5_ref (separate refine effect report)
                        uu_k5r = max([u_com] + u_bc_r + u_pp_r)
                        us_bc_k5r = max([u_com] + u_bc_r)
                        us_pp_k5r = max([u_com] + u_pp_r)
                        uo_bc_k5r, _, _, tb, cb = eval_online_u(g, st, G, tab, h, var, S, c_com, w_com, bc_props, True)
                        uo_pp_k5r, _, _, tp, cp = eval_online_u(g, st, G, tab, h, var, S, c_com, w_com, pp_props, True)

                        recs.append(dict(
                            sc=sc_id, n_veh=n_veh, seed=seed, t=t,
                            # K5 no refine
                            bc_u_union=uu_k5, bc_u_set=us_bc_k5, bc_u_on=uo_bc_k5,
                            pp_u_union=uu_k5, pp_u_set=us_pp_k5, pp_u_on=uo_pp_k5,
                            # K2 no refine
                            k2_bc_u_union=uu_k2, k2_bc_u_set=us_bc_k2, k2_bc_u_on=uo_bc_k2,
                            k2_pp_u_union=uu_k2, k2_pp_u_set=us_pp_k2, k2_pp_u_on=uo_pp_k2,
                            # K5 with refine
                            r_bc_u_union=uu_k5r, r_bc_u_set=us_bc_k5r, r_bc_u_on=uo_bc_k5r,
                            r_pp_u_union=uu_k5r, r_pp_u_set=us_pp_k5r, r_pp_u_on=uo_pp_k5r,
                            tb=tb, cb=cb, tp=tp, cp=cp,
                        ))

                        # Advance BC orig K5r trajectory identically to ppo_cand_audit.py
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
            print(f'decomposed states: {g_idx+1}/{len(dev_gs)} snapshots (n_states={n_states})', flush=True)

    assert n_states > 0
    print(f'completed state loop: n_states={n_states} (pure BC K5r orig trajectory)', flush=True)
    scenes = sorted({r['sc'] for r in recs})
    assert len(scenes) == 21

    def build_pair_diff(subset, bp='bc_', pp='pp_'):
        by_sc = collections.defaultdict(list)
        for r in subset:
            by_sc[r['sc']].append(r)
        sc_keys = sorted(by_sc.keys())
        out = {}
        for metric, fn in (
            ('u_set', lambda r, p: r[f'{p}u_set']),
            ('u_online', lambda r, p: r[f'{p}u_on']),
            ('l_gen', lambda r, p: max(r[f'{p}u_union'] - r[f'{p}u_set'], 0.0)),
            ('l_sel', lambda r, p: max(r[f'{p}u_set'] - r[f'{p}u_on'], 0.0)),
            ('l_tot', lambda r, p: max(r[f'{p}u_union'] - r[f'{p}u_on'], 0.0)),
            ('true_recall_1e9', lambda r, p: 100.0 * float(r[f'{p}u_set'] >= r[f'{p}u_union'] - 1e-9)),
            ('online_hit_1e9', lambda r, p: 100.0 * float(r[f'{p}u_on'] >= r[f'{p}u_union'] - 1e-9)),
            ('own_sel_hit_1e9', lambda r, p: 100.0 * float(r[f'{p}u_on'] >= r[f'{p}u_set'] - 1e-9)),
            ('true_recall_1e4', lambda r, p: 100.0 * float(r[f'{p}u_set'] >= r[f'{p}u_union'] - 1e-4)),
            ('online_hit_1e4', lambda r, p: 100.0 * float(r[f'{p}u_on'] >= r[f'{p}u_union'] - 1e-4)),
        ):
            sc_diffs = [float(np.mean([fn(r, pp) - fn(r, bp) for r in by_sc[sc]])) for sc in sc_keys]
            out[metric] = paired_ci(sc_diffs)
        return out

    # Primary: K5_no_ref
    k5_bc = summarize_records(recs, 'bc_')
    k5_pp = summarize_records(recs, 'pp_')
    k5_diff = build_pair_diff(recs, 'bc_', 'pp_')

    # Secondary: K2_no_ref
    k2_bc = summarize_records(recs, 'k2_bc_')
    k2_pp = summarize_records(recs, 'k2_pp_')
    k2_diff = build_pair_diff(recs, 'k2_bc_', 'k2_pp_')

    # Separate refine() report: K5_ref
    k5r_bc = summarize_records(recs, 'r_bc_')
    k5r_pp = summarize_records(recs, 'r_pp_')
    k5r_diff = build_pair_diff(recs, 'r_bc_', 'r_pp_')
    ref_delta = dict(
        bc_set_delta=float(np.mean([r['r_bc_u_set'] - r['bc_u_set'] for r in recs])),
        pp_set_delta=float(np.mean([r['r_pp_u_set'] - r['pp_u_set'] for r in recs])),
        bc_on_delta=float(np.mean([r['r_bc_u_on'] - r['bc_u_on'] for r in recs])),
        pp_on_delta=float(np.mean([r['r_pp_u_on'] - r['pp_u_on'] for r in recs])),
        bc_trig=int(sum(r['tb'] for r in recs)),
        bc_chg=int(sum(r['cb'] for r in recs)),
        pp_trig=int(sum(r['tp'] for r in recs)),
        pp_chg=int(sum(r['cp'] for r in recs)),
    )

    # Breakdowns on K5_no_ref
    def group_breakdown(group_key):
        groups = collections.defaultdict(list)
        for r in recs:
            groups[r[group_key]].append(r)
        return {
            str(k): dict(
                n=len(groups[k]),
                bc=summarize_records(groups[k], 'bc_'),
                pp=summarize_records(groups[k], 'pp_'),
            )
            for k in sorted(groups.keys())
        }

    by_slot = group_breakdown('t')
    by_nveh = group_breakdown('n_veh')
    by_seed = group_breakdown('seed')
    by_scene = group_breakdown('sc')

    summary = dict(
        n_states=n_states,
        n_dev_scenes=len(scenes),
        n_dev_snapshots=len(dev_gs),
        n_seeds=len(seeds),
        primary_k5_no_ref=dict(bc=k5_bc, ppo=k5_pp, ppo_minus_bc=k5_diff),
        secondary_k2_no_ref=dict(bc=k2_bc, ppo=k2_pp, ppo_minus_bc=k2_diff),
        refine_k5_ref=dict(bc=k5r_bc, ppo=k5r_pp, ppo_minus_bc=k5r_diff, delta_vs_no_ref=ref_delta),
        breakdowns_k5_no_ref=dict(by_slot=by_slot, by_nveh=by_nveh, by_seed=by_seed, by_scene=by_scene),
    )
    dv.save(OUT / 'summary.json', summary)

    # Write clean UTF-8 Chinese report directly from Python
    def fmt_ci(c, nd=4, pct=False):
        s = '%' if pct else ''
        return f"{c['mean']:+.{nd}f}{s} [{c['lo']:+.{nd}f}, {c['hi']:+.{nd}f}] {c['wtl'][0]}/{c['wtl'][1]}/{c['wtl'][2]}"

    lines = [
        '# 零重训候选生成损失 vs 在线择优损失精确分解（开发集 21 场景 / 105 快照 × 6 冻结种子）',
        '',
        f'- 同状态样本数：`{n_states}` 个活跃决策状态（全部取自 `BC` `orig` 轨迹，零重训、未触碰 37 个留出场景）。',
        '- 说明：`U_union*` 仅表示有限候选集合 `BC Top-4 ∪ PPO Top-4 ∪ Common` 内的**事后参考最大值**，**不是**全局理论上限。',
        '- 恒等分解：`L_gen = U_union* - U_set*`（候选生成损失），`L_sel = U_set* - U_online`（在线择优损失），`L_tot = L_gen + L_sel`。',
        '',
        '## 1. 主分解：无功率细化统一候选池（`K5_no_ref`）',
        '',
        '| 指标 | BC | PPO (`pair_v2`) | `PPO - BC` [21 场景 95% CI, W/T/L] |',
        '| :--- | :---: | :---: | :---: |',
        f"| `U_union*`（有限联合参考） | {k5_bc['u_union']:.4f} | {k5_pp['u_union']:.4f} | 0.0000 |",
        f"| `U_set*`（自身候选事后最优） | {k5_bc['u_set']:.4f} | {k5_pp['u_set']:.4f} | {fmt_ci(k5_diff['u_set'])} |",
        f"| `U_online`（实际在线选择） | {k5_bc['u_online']:.4f} | {k5_pp['u_online']:.4f} | {fmt_ci(k5_diff['u_online'])} |",
        f"| **`L_gen`（候选生成损失）** | **{k5_bc['l_gen']:.4f}** ({k5_bc['gen_share_pct']:.1f}%) | **{k5_pp['l_gen']:.4f}** ({k5_pp['gen_share_pct']:.1f}%) | {fmt_ci(k5_diff['l_gen'])} |",
        f"| **`L_sel`（在线择优损失）** | **{k5_bc['l_sel']:.4f}** ({k5_bc['sel_share_pct']:.1f}%) | **{k5_pp['l_sel']:.4f}** ({k5_pp['sel_share_pct']:.1f}%) | {fmt_ci(k5_diff['l_sel'])} |",
        f"| `L_tot`（总损失） | {k5_bc['l_tot']:.4f} | {k5_pp['l_tot']:.4f} | {fmt_ci(k5_diff['l_tot'])} |",
        '',
        '### 真正候选集合召回率 vs 在线最终命中率（含近似最优容差）',
        '',
        '| 容差 `eps` | BC 集合最优召回 | PPO 集合最优召回 | BC 在线命中联合最优 | PPO 在线命中联合最优 | BC 自身集合内选中率 | PPO 自身集合内选中率 |',
        '| :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for eps in EPS_LIST:
        ek = f'{eps:g}'
        cb = k5_bc['coverage'][ek]; cp = k5_pp['coverage'][ek]
        lines.append(
            f"| `{ek}` | **{cb['true_recall_pct']:.2f}%** | **{cp['true_recall_pct']:.2f}%** | "
            f"{cb['online_hit_pct']:.2f}% | {cp['online_hit_pct']:.2f}% | "
            f"{cb['own_sel_hit_pct']:.2f}% | {cp['own_sel_hit_pct']:.2f}% |"
        )

    lines.extend([
        '',
        '### 逐状态互斥归因（`K5_no_ref`）',
        '',
        '| 容差 / 方法 | 均无损失 | 仅生成损失 (`L_gen>eps`) | 仅择优损失 (`L_sel>eps`) | 两者皆有 | 条件均值 `L_gen` / `L_sel` |',
        '| :--- | :---: | :---: | :---: | :---: | :---: |',
    ])
    for eps_label, mk in (('1e-9', 'state_mix_1e9'), ('1e-4', 'state_mix_1e4')):
        for name, d in (('BC', k5_bc), ('PPO', k5_pp)):
            m = d[mk]
            lines.append(
                f"| `{eps_label}` {name} | {m['both_zero_pct']:.2f}% | {m['gen_only_pct']:.2f}% | "
                f"{m['sel_only_pct']:.2f}% | {m['both_pos_pct']:.2f}% | "
                f"{m['gen_cond_mean']:.4f} ({m['gen_pos_n']}) / {m['sel_cond_mean']:.4f} ({m['sel_pos_n']}) |"
            )

    lines.extend([
        '',
        '## 2. 分时隙拆解（`K5_no_ref`）',
        '',
        '| 时隙 | 样本数 | BC `L_gen` / `L_sel` (占比) | PPO `L_gen` / `L_sel` (占比) | 集合召回 BC / PPO (`1e-9`) | 在线命中 BC / PPO (`1e-9`) |',
        '| :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    for k in sorted(by_slot.keys(), key=int):
        g = by_slot[k]; b = g['bc']; p = g['pp']
        lines.append(
            f"| 槽 {int(k)+1} | {g['n']} | {b['l_gen']:.4f} / {b['l_sel']:.4f} ({b['gen_share_pct']:.0f}%/{b['sel_share_pct']:.0f}%) | "
            f"{p['l_gen']:.4f} / {p['l_sel']:.4f} ({p['gen_share_pct']:.0f}%/{p['sel_share_pct']:.0f}%) | "
            f"{b['coverage']['1e-09']['true_recall_pct']:.2f}% / {p['coverage']['1e-09']['true_recall_pct']:.2f}% | "
            f"{b['coverage']['1e-09']['online_hit_pct']:.2f}% / {p['coverage']['1e-09']['online_hit_pct']:.2f}% |"
        )

    lines.extend([
        '',
        '## 3. 分车辆数拆解（`K5_no_ref`，注：2 车/5 车各仅 1 个开发场景）',
        '',
        '| 车辆数 | 样本数 | BC `L_gen` / `L_sel` (占比) | PPO `L_gen` / `L_sel` (占比) | 集合召回 BC / PPO (`1e-9`) | 在线命中 BC / PPO (`1e-9`) |',
        '| :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    for k in sorted(by_nveh.keys(), key=int):
        g = by_nveh[k]; b = g['bc']; p = g['pp']
        lines.append(
            f"| {k} 车 | {g['n']} | {b['l_gen']:.4f} / {b['l_sel']:.4f} ({b['gen_share_pct']:.0f}%/{b['sel_share_pct']:.0f}%) | "
            f"{p['l_gen']:.4f} / {p['l_sel']:.4f} ({p['gen_share_pct']:.0f}%/{p['sel_share_pct']:.0f}%) | "
            f"{b['coverage']['1e-09']['true_recall_pct']:.2f}% / {p['coverage']['1e-09']['true_recall_pct']:.2f}% | "
            f"{b['coverage']['1e-09']['online_hit_pct']:.2f}% / {p['coverage']['1e-09']['online_hit_pct']:.2f}% |"
        )

    lines.extend([
        '',
        '## 4. 分种子拆解（`K5_no_ref`）',
        '',
        '| 种子 | 样本数 | BC `L_gen` / `L_sel` | PPO `L_gen` / `L_sel` | 集合召回 BC / PPO (`1e-9`) | `PPO - BC` `U_set*` / `U_on` |',
        '| :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    for k in sorted(by_seed.keys(), key=int):
        g = by_seed[k]; b = g['bc']; p = g['pp']
        lines.append(
            f"| {k} | {g['n']} | {b['l_gen']:.4f} / {b['l_sel']:.4f} | {p['l_gen']:.4f} / {p['l_sel']:.4f} | "
            f"{b['coverage']['1e-09']['true_recall_pct']:.2f}% / {p['coverage']['1e-09']['true_recall_pct']:.2f}% | "
            f"{p['u_set']-b['u_set']:+.4f} / {p['u_online']-b['u_online']:+.4f} |"
        )

    lines.extend([
        '',
        '## 5. 分场景摘要（`K5_no_ref`，按 `PPO - BC` `U_set*` 排序）',
        '',
        '| 场景 | 样本数 | BC `L_gen` / `L_sel` | PPO `L_gen` / `L_sel` | `PPO - BC` `U_set*` | `PPO - BC` `U_on` |',
        '| :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    sc_sorted = sorted(by_scene.items(), key=lambda kv: -(kv[1]['pp']['u_set'] - kv[1]['bc']['u_set']))
    for k, g in sc_sorted:
        b = g['bc']; p = g['pp']
        lines.append(
            f"| sc {k} | {g['n']} | {b['l_gen']:.4f} / {b['l_sel']:.4f} | {p['l_gen']:.4f} / {p['l_sel']:.4f} | "
            f"{p['u_set']-b['u_set']:+.4f} | {p['u_online']-b['u_online']:+.4f} |"
        )

    lines.extend([
        '',
        '## 6. 补充：`K2_no_ref` 与功率细化 `refine()` 独立影响',
        '',
        f"- **`K2_no_ref`**：BC `L_gen={k2_bc['l_gen']:.4f} ({k2_bc['gen_share_pct']:.1f}%)`, `L_sel={k2_bc['l_sel']:.4f} ({k2_bc['sel_share_pct']:.1f}%)`, 集合召回 `{k2_bc['coverage']['1e-09']['true_recall_pct']:.2f}%`；"
        f"PPO `L_gen={k2_pp['l_gen']:.4f} ({k2_pp['gen_share_pct']:.1f}%)`, `L_sel={k2_pp['l_sel']:.4f} ({k2_pp['sel_share_pct']:.1f}%)`, 集合召回 `{k2_pp['coverage']['1e-09']['true_recall_pct']:.2f}%`。",
        f"- **`K5_ref`（带 `refine()`）**：BC `U_set*={k5r_bc['u_set']:.4f}`, `U_on={k5r_bc['u_online']:.4f}`, `L_gen={k5r_bc['l_gen']:.4f} ({k5r_bc['gen_share_pct']:.1f}%)`, `L_sel={k5r_bc['l_sel']:.4f} ({k5r_bc['sel_share_pct']:.1f}%)`；"
        f"PPO `U_set*={k5r_pp['u_set']:.4f}`, `U_on={k5r_pp['u_online']:.4f}`, `L_gen={k5r_pp['l_gen']:.4f} ({k5r_pp['gen_share_pct']:.1f}%)`, `L_sel={k5r_pp['l_sel']:.4f} ({k5r_pp['sel_share_pct']:.1f}%)`。",
        f"- **`refine()` 相对 `no_ref` 净增量**：BC `ΔU_set*={ref_delta['bc_set_delta']:+.4f}`, `ΔU_on={ref_delta['bc_on_delta']:+.4f}`（触发 `{ref_delta['bc_trig']}` / 修改 `{ref_delta['bc_chg']}`）；"
        f"PPO `ΔU_set*={ref_delta['pp_set_delta']:+.4f}`, `ΔU_on={ref_delta['pp_on_delta']:+.4f}`（触发 `{ref_delta['pp_trig']}` / 修改 `{ref_delta['pp_chg']}`）。",
        f"- `K5_ref` 配对差值：`PPO - BC` `U_set* = {fmt_ci(k5r_diff['u_set'])}`, `U_on = {fmt_ci(k5r_diff['u_online'])}`。",
        '',
    ])
    (OUT / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'wrote {OUT / "report.md"} and {OUT / "summary.json"}', flush=True)


if __name__ == '__main__':
    run()
