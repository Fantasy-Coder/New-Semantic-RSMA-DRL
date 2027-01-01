"""Step 2.5: True-baseline strict equivalence audit for BOTH orig and final lexico_s5 QoS.

Fixes both audit gaps flagged in GPT's review of d8cfc48:
  1. Captures full traces directly from the TRUE frozen original functions
     (alpha_fair.episode and qos_lexico_dev.episode_lexico) via outer monkey-patch
     hooks — never from stage2_episode(use_batched_topk=False).
  2. Verifies slot-by-slot across ALL 105 dev snapshots x ALL 6 frozen seeds:
       - Discrete EXACT match: mode, user subset, packed items, wire bytes,
         fragment cache st[1], delivery ledger led, received state st[0], change flag,
         sent/eff/rx counters.
       - Continuous explicit max_abs_diff: power vector, beam matrix w,
         predicted capacity cap, driving utility U, global IoU, near IoU.
  3. Integrates the verified equivalent acceleration (fast2.encode, equiv_beams,
     learned_topk_batched) into the FINAL lexico_s5 QoS path (preserving slot-4
     critical-box override, fix_gate, lex_select, and refine protection).
  4. Fair single-thread CPU, batch=1, warmup, 2 interleaved timing rounds with
     audit hooks completely OFF, reported separately for orig and lexico_s5.

Zero new optimizations, zero changes to weights/physics/reward/K/refine, zero holdout37.

Run: python -B -m downlink.stage25_equiv_audit
"""
import collections
import time
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import torch

from . import dev6 as dv
from . import fast2 as f2
from . import qos_lexico_dev as q
from .alpha_fair import a, episode as orig_episode
from .driving_objective import reference, utility
from .equiv_beams import canonical
from .qos_requests import requests
from .stage2_equiv_accel import learned_topk_batched, pct_stats

OUT = a.OUT / 'stage25_equiv_audit'
clock = q.clock


@torch.inference_mode()
def episode_lexico_fast(g, slots, model, kind, net, seed, K, arm, crit_set, arm_name):
    """Exact Stage-2 equivalent acceleration integrated into qos_lexico_dev.episode_lexico."""
    st = a.empty(g)
    led = {}
    tab = None
    rows = []
    fix_gate = arm_name in ('slack1_override_fixed', 'lexico_s5')
    use_lex = (arm_name == 'lexico_s5')
    orig_select_rsma = a.ref.select_rsma_action
    orig_builder = a.ref.build_orders_v2
    ov_builder = q.make_override_builder(orig_builder, crit_set)
    lex_select = q.make_lexico_selector(orig_select_rsma, crit_set, ov_builder)
    n_veh = len(g)

    def count_crit_done(act, done):
        if not act:
            return 0
        s = set()
        for _, items, _ in act[1]:
            for u, k, j, take, left in items:
                if j == 1 and (u, k) in crit_set and done[u].get(k, 0) == 0 and take == left:
                    s.add((u, k))
        return len(s)

    for t, (H, G, post) in enumerate(slots):
        start = clock()
        if not t:
            f2.encode(model, g)
        base_active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        crit_undeliv = (
            t == 4
            and any(
                d.get(k, 0) == 0
                for u, (s, d) in enumerate(zip(g, st[0]))
                for k in s['o']
                if (u, k) in crit_set
            )
        )
        active = base_active or (fix_gate and crit_undeliv)
        act = w = None
        change = 0

        def step_select(grp, state, pol, cs):
            if use_lex and t == 4:
                return lex_select(grp, state, cs, pol, (1, 2), 'nofb_rel')
            return a.select(grp, state, pol, cs)

        if active and kind == 'RSMA':
            cs, ws = a.fast(g, H, post, t, 'CPM', legacy8=False)
            act = step_select(g, st, 'CPM', cs)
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
                    [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in learned_topk_batched(net, x[None], K)]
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
            act = step_select(g, st, 'CPM', cs)
            if act:
                ix = act[2]
                w = ws[ix]
                if arm and act[3][-1] == 'M':
                    if use_lex and t == 4:
                        c0 = count_crit_done(act, st[0])
                        act_r, w_r, ch_r = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
                        if count_crit_done(act_r, st[0]) >= c0:
                            act, w, change = act_r, w_r, ch_r
                    else:
                        act, w, change = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
        a.wire(g, act)
        ms = (clock() - start) / 1e6
        st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
        if tab is None:
            tab = reference(g)
        scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
        rows.append([
            g[0]['sc'], g[0]['fr'], seed, arm, t,
            100.0 * utility(tab, st[0]),
            100.0 * np.mean([u for u, _ in scores]),
            100.0 * np.mean([v for _, v in scores if v is not None]),
            ms if active else 0.0,
            change,
            *[r.get(k, 0) for k in ('sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p')],
            n_veh,
        ])
    return rows


def capture_full_trace(fn, g, slots, model, kind, net, seed, K, arm, crit_set=None, arm_name=None):
    """Capture complete discrete + continuous traces from ANY episode function via outer hooks."""
    orig_apply = a.apply
    orig_select = a.select
    orig_wire = a.wire
    orig_make_lex = q.make_lexico_selector
    trace = []
    last_wire = [None]
    cap_by_act_id = {}

    def record_cap(cs, out):
        if out is not None and cs is not None:
            idx = out[2]
            for c_item in cs:
                if c_item[3] == idx:
                    cap_by_act_id[id(out)] = np.array(c_item[2], dtype=np.float64, copy=True)
                    break

    def hook_select(grp, state, pol, cs):
        out = orig_select(grp, state, pol, cs)
        record_cap(cs, out)
        return out

    def hook_make_lex(orig_sel, cs_set, ov_b):
        sel_fn = orig_make_lex(orig_sel, cs_set, ov_b)
        def wrapped_lex(group, state, cands, pol, levels, sem_mode):
            out = sel_fn(group, state, cands, pol, levels, sem_mode)
            record_cap(cands, out)
            return out
        return wrapped_lex

    def hook_wire(grp, act):
        out = orig_wire(grp, act)
        last_wire[0] = out
        return out

    def hook_apply(st, led, act, pol, w, G, t):
        # Exact 1-to-1 lookup for the ACTUALLY executed action object (handles refine & lex_select)
        cap_chosen = None if act is None else cap_by_act_id.get(id(act))
        w_copy = None if w is None else np.array(w, copy=True)
        p_vec = None if w_copy is None else (np.abs(w_copy) ** 2).sum(axis=0)
        wire_snap = canonical(last_wire[0])
        res = orig_apply(st, led, act, pol, w, G, t)
        st_after, led_after, r_after = res
        disc = None if act is None else (
            act[3][-1],
            tuple(act[3][:-1]),
            tuple((sz, tuple((u, k, j, tk, lf) for u, k, j, tk, lf in items), bool(is_c)) for sz, items, is_c in act[1]),
        )
        trace.append(dict(
            disc=disc,
            wire=wire_snap,
            done=canonical(deepcopy(st_after[0])),
            parts=canonical(deepcopy(st_after[1])),
            ledger=canonical(deepcopy(led_after)),
            w=w_copy,
            p=p_vec,
            cap=cap_chosen,
            has_act=(act is not None),
        ))
        last_wire[0] = None
        cap_by_act_id.clear()
        return res

    with (
        patch.object(a, 'select', hook_select),
        patch.object(q, 'make_lexico_selector', hook_make_lex),
        patch.object(a, 'wire', hook_wire),
        patch.object(a, 'apply', hook_apply),
    ):
        if arm_name is None:
            rows = fn(g, slots, model, kind, net, seed, K, arm)
        else:
            rows = fn(g, slots, model, kind, net, seed, K, arm, crit_set, arm_name)
    return rows, trace


def audit_arm(gs, model, jobs, arm_name):
    max_w = max_p = max_cap = max_u = max_g = max_n = 0.0
    disc_mismatches = 0
    tol_violations = 0
    cap_missing = 0
    checked = 0
    examples = []
    TOL_W, TOL_P, TOL_CAP, TOL_MET = 1e-6, 1e-6, 1e-2, 1e-9
    for g in gs:
        slots = a.slots(g)
        crit_set = {(r['car'], r['obj']) for r in requests(g)[0]} if arm_name == 'lexico_s5' else None
        for name, kind, net, seed, K, arm in jobs:
            if arm_name == 'orig':
                r_ref, t_ref = capture_full_trace(orig_episode, g, slots, model, kind, net, seed, K, arm)
                r_opt, t_opt = capture_full_trace(episode_lexico_fast, g, slots, model, kind, net, seed, K, arm, crit_set=set(), arm_name='orig')
            else:
                r_ref, t_ref = capture_full_trace(q.episode_lexico, g, slots, model, kind, net, seed, K, arm, crit_set=crit_set, arm_name='lexico_s5')
                r_opt, t_opt = capture_full_trace(episode_lexico_fast, g, slots, model, kind, net, seed, K, arm, crit_set=crit_set, arm_name='lexico_s5')
            for t in range(len(r_ref)):
                checked += 1
                a_r, a_o = t_ref[t], t_opt[t]
                rr, ro = r_ref[t], r_opt[t]
                disc_ok = (
                    a_r['disc'] == a_o['disc']
                    and a_r['wire'] == a_o['wire']
                    and a_r['done'] == a_o['done']
                    and a_r['parts'] == a_o['parts']
                    and a_r['ledger'] == a_o['ledger']
                    and rr[9:16] == ro[9:16]
                )
                dw = 0.0 if (a_r['w'] is None and a_o['w'] is None) else float(np.max(np.abs(a_r['w'] - a_o['w'])))
                dp = 0.0 if (a_r['p'] is None and a_o['p'] is None) else float(np.max(np.abs(a_r['p'] - a_o['p'])))
                cap_ok = True
                if not a_r['has_act'] and not a_o['has_act']:
                    dc = 0.0
                elif a_r['cap'] is None or a_o['cap'] is None:
                    dc = float('inf')
                    cap_ok = False
                    cap_missing += 1
                else:
                    dc = float(np.max(np.abs(a_r['cap'] - a_o['cap'])))
                du = abs(rr[5] - ro[5])
                dg = abs(rr[6] - ro[6])
                dn = abs(rr[7] - ro[7])
                max_w = max(max_w, dw); max_p = max(max_p, dp)
                if np.isfinite(dc):
                    max_cap = max(max_cap, dc)
                max_u = max(max_u, du); max_g = max(max_g, dg); max_n = max(max_n, dn)
                tol_ok = (cap_ok and dw <= TOL_W and dp <= TOL_P and dc <= TOL_CAP and du <= TOL_MET and dg <= TOL_MET and dn <= TOL_MET)
                if not disc_ok:
                    disc_mismatches += 1
                if not tol_ok:
                    tol_violations += 1
                if not disc_ok or not tol_ok:
                    if len(examples) < 5:
                        examples.append(dict(
                            arm=arm_name, method=name, sc=g[0]['sc'], fr=g[0]['fr'], seed=seed, t=t,
                            disc_ok=disc_ok, tol_ok=tol_ok, cap_ok=cap_ok, dw=dw, dp=dp, dc=dc, du=du,
                        ))
    res = dict(
        arm=arm_name, slots_checked=checked,
        disc_mismatches=disc_mismatches, tol_violations=tol_violations, cap_missing=cap_missing,
        tolerances=dict(w=TOL_W, p=TOL_P, cap_bits=TOL_CAP, metrics=TOL_MET),
        max_w=max_w, max_p=max_p, max_cap=max_cap,
        max_u=max_u, max_g=max_g, max_n=max_n, examples=examples,
    )
    print(
        f"[audit {arm_name:9s}] checked={checked} disc_mismatches={disc_mismatches} tol_violations={tol_violations} cap_missing={cap_missing} "
        f"max_diff(w/p/cap/U/g/n)=({max_w:.2e}/{max_p:.2e}/{max_cap:.2e}/{max_u:.2e}/{max_g:.2e}/{max_n:.2e})",
        flush=True,
    )
    return res


def benchmark_arm(gs, model, jobs, arm_name):
    """Single-thread CPU, batch=1, warmup, 2 interleaved rounds, NO audit hooks."""
    warm = set()
    for g in gs:
        if len(g) not in warm:
            sl = a.slots(g)
            cs_set = {(r['car'], r['obj']) for r in requests(g)[0]} if arm_name == 'lexico_s5' else set()
            for j in jobs:
                if arm_name == 'orig':
                    orig_episode(g, sl, model, *j[1:])
                else:
                    q.episode_lexico(g, sl, model, *j[1:], cs_set, 'lexico_s5')
                episode_lexico_fast(g, sl, model, *j[1:], cs_set, arm_name)
            warm.add(len(g))

    timings = {k: collections.defaultdict(list) for k in ('old', 'fast')}
    rng = np.random.default_rng(202625 if arm_name == 'orig' else 202626)
    t0 = time.time()
    for rep in range(2):
        for n, ix in enumerate(rng.permutation(len(gs))):
            g = gs[ix]
            sl = a.slots(g)
            cs_set = {(r['car'], r['obj']) for r in requests(g)[0]} if arm_name == 'lexico_s5' else set()
            for j in rng.permutation(len(jobs)):
                name, kind, net, seed, K, arm_r = jobs[j]
                order = (0, 1) if (rep + n + j) % 2 == 0 else (1, 0)
                for m_id in order:
                    if m_id == 0:
                        rs = orig_episode(g, sl, model, kind, net, seed, K, arm_r) if arm_name == 'orig' else q.episode_lexico(g, sl, model, kind, net, seed, K, arm_r, cs_set, 'lexico_s5')
                        key = 'old'
                    else:
                        rs = episode_lexico_fast(g, sl, model, kind, net, seed, K, arm_r, cs_set, arm_name)
                        key = 'fast'
                    for r in rs:
                        if r[8] > 0:
                            timings[key][name].append(r[8])
        print(f"timing {arm_name} round {rep+1}/2 done ({time.time()-t0:.1f}s)", flush=True)

    out = {}
    print(f"\n=== Timing {arm_name} (105 dev snapshots, 6 seeds, 2 rounds, 1 CPU thread, no hooks) ===", flush=True)
    for name in ('Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K5r'):
        po = pct_stats(timings['old'][name])
        pf = pct_stats(timings['fast'][name])
        out[name] = dict(old=po, fast=pf, speedup_p50=po[0] / max(pf[0], 1e-9), speedup_p95=po[1] / max(pf[1], 1e-9))
        print(f"  {name:12s} | old={po[0]:6.2f}/{po[1]:6.2f}ms -> fast={pf[0]:5.2f}/{pf[1]:6.2f}ms | {po[0]/pf[0]:.2f}x (P95 {po[1]/pf[1]:.2f}x)", flush=True)
    return out


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    model, dev_gs = dv.dev()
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
    assert len(jobs) == 15

    # 1. Full true-baseline strict equivalence audit on BOTH orig and lexico_s5 (105 snapshots x 6 seeds each = 15,750 slots!)
    audits = {}
    for arm_name in ('orig', 'lexico_s5'):
        audits[arm_name] = audit_arm(dev_gs, model, jobs, arm_name)
        assert audits[arm_name]['disc_mismatches'] == 0 and audits[arm_name]['tol_violations'] == 0, f"Mismatch in {arm_name}: {audits[arm_name]['examples']}"

    # 2. Fair interleaved timing with ZERO audit hooks
    bench = {}
    for arm_name in ('orig', 'lexico_s5'):
        bench[arm_name] = benchmark_arm(dev_gs, model, jobs, arm_name)

    dv.save(OUT / 'summary.json', dict(audits=audits, bench=bench))

    lines = [
        '# Step 2.5：最终主方案（`orig` 与 `lexico_s5`）严格等价性审计与公平耗时',
        '',
        '直接从**冻结原始执行路径**（`alpha_fair.episode` 与 `qos_lexico_dev.episode_lexico`）捕获完整动作、功率、波束矩阵 `w`、预测容量 `cap`、线序字节、分片缓存 `st[1]`、完整交付账本 `led`、接收状态 `st[0]`、驾驶效用 `U`、全局/近场 IoU，与加速版逐槽比对。',
        '显式容差：`w <= 1e-6`，`p <= 1e-6`，`cap <= 1e-2 bits`，`U / gIoU / nIoU <= 1e-9`；所有离散项要求 **100% 精确一致**。',
        '',
        '## 1. 严格等价性核验汇总（21 开发场景 / 105 快照 × 6 冻结种子）',
        '',
        '| 模式 | 核验时隙 | 离散不一致 | 容差越界 | `max Δw` | `max Δp` | `max Δcap (bits)` | `max ΔU` | `max ΔgIoU` | `max ΔnIoU` |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for arm_name in ('orig', 'lexico_s5'):
        au = audits[arm_name]
        lines.append(
            f"| `{arm_name}` | {au['slots_checked']} | **{au['disc_mismatches']}** | **{au['tol_violations']}** | "
            f"{au['max_w']:.2e} | {au['max_p']:.2e} | {au['max_cap']:.2e} | "
            f"{au['max_u']:.2e} | {au['max_g']:.2e} | {au['max_n']:.2e} |"
        )
    lines.extend(['', '## 2. 公平交错耗时（单线程 CPU，`batch=1`，无审计钩子，2 轮，ms）', ''])
    for arm_name in ('orig', 'lexico_s5'):
        lines.extend([
            f'### `{arm_name}`', '',
            '| 方法 | 原 P50 / P95 | 加速后 P50 / P95 | P50 加速比 | P95 加速比 |',
            '| :--- | :---: | :---: | :---: | :---: |',
        ])
        for name in ('Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K5r'):
            b = bench[arm_name][name]
            lines.append(
                f"| {name} | {b['old'][0]:.2f} / {b['old'][1]:.2f} | "
                f"{b['fast'][0]:.2f} / {b['fast'][1]:.2f} | {b['speedup_p50']:.2f}× | {b['speedup_p95']:.2f}× |"
            )
        lines.append('')
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Saved {OUT / "summary.json"} and {OUT / "report.md"}', flush=True)


if __name__ == '__main__':
    l, n, p = dv.single()
    with l, n, p:
        run()
