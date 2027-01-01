"""Step 3A: Compute-Latency-Aware Deadline Evaluation on DEV (zero-retrain, lexico_s5).

Follows downlink/audit/stage3a_deadline_eval/plan.md strictly:
  - Uses Step 2.5 verified equivalent accelerated lexico_s5 execution path
  - Evaluates Common, heur95_K5r, RSMA, bc_K5r (6 seeds), pair_v2_K5r (6 seeds)
    on all 21 dev scenes / 105 snapshots (zero holdout37 access, zero new FBL model)
  - Two timing models side by side:
      1. air_only      : T_slot = 1.0 ms per slot (original 5-slot model -> 1..5 ms)
      2. serial_cpu_air: cum_t = sum_{i<=t} (ms_i + 1.0) using ACTUAL measured per-slot
                         single-thread CPU latency ms_i (NEVER P50 * slots)
  - Preliminary budget sweep: B in (5, 10, 20, 50) ms (sensitivity analysis only)
  - Mutually exclusive failure attribution summing strictly to 100% of critical requests:
      delivered | timeout_late | decode_failed | fragment_incomplete | unscheduled

Run: python -B -m downlink.stage3a_deadline_eval
"""
import collections
import time
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import torch

from . import dev6 as dv
from . import qos_lexico_dev as q
from .alpha_fair import a
from .driving_objective import reference, utility
from .qos_requests import requests
from .stage25_equiv_audit import episode_lexico_fast

OUT = a.OUT / 'stage3a_deadline_eval'
T_SLOT_MS = 1.0
BUDGETS = (5.0, 10.0, 20.0, 50.0)


@torch.inference_mode()
def trace_episode_fast(g, slots, model, kind, net, seed, K, arm_r, req):
    """Run verified accelerated lexico_s5 and record per-slot timing, state snapshots, and request events."""
    crit_set = {(r['car'], r['obj']) for r in req}
    idx = {(r['car'], r['obj']): i for i, r in enumerate(req)}
    orig_apply = a.apply
    slot_states = []  # done state after slot t (0..4)
    slot_rx = []      # (sent_c, sent_p, eff_c, eff_p, rx_c, rx_p)
    req_events = [dict(first_done_t=None, attempted_in_t=[], decode_fail_in_t=[], partial_in_t=[]) for _ in req]

    def hook_apply(st, led, act, pol, w, G, t):
        before = deepcopy(st[0])
        res = orig_apply(st, led, act, pol, w, G, t)
        st_after, led_after, r = res
        slot_states.append(deepcopy(st_after[0]))
        slot_rx.append(tuple(r.get(k, 0) for k in ('sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p')))
        if act is not None:
            actual = a.ar.rates(G[None], w[None], a.RES)[0, 0]
            c_size = act[1][0][0]
            for size, items, is_c in act[1]:
                if size <= 0 or not items:
                    continue
                for u, k, j, take, left in items:
                    if (u, k) not in idx:
                        continue
                    rec = req_events[idx[u, k]]
                    if rec['first_done_t'] is not None:
                        continue
                    if j in (1, 2):
                        rec['attempted_in_t'].append(t)
                        decoded_ok = not (c_size > actual[u, 0] or (not is_c and size > actual[u, 1]))
                        if not decoded_ok:
                            rec['decode_fail_in_t'].append(t)
                        elif take == left:
                            if st_after[0][u].get(k, 0) >= 1 and before[u].get(k, 0) == 0:
                                rec['first_done_t'] = t
                            else:
                                rec['decode_fail_in_t'].append(t)
                        else:
                            rec['partial_in_t'].append(t)
        return res

    with patch.object(a, 'apply', hook_apply):
        rows = episode_lexico_fast(g, slots, model, kind, net, seed, K, arm_r, crit_set, 'lexico_s5')

    # Note: hook overhead is excluded from ms? Wait — hook runs strictly inside a.apply,
    # which is AFTER `ms = (clock() - start) / 1e6` in episode_lexico_fast! So ms is 100% hook-free!
    slot_ms = [float(r[8]) for r in rows]
    tab = reference(g)
    u_by_t = [100.0 * utility(tab, d) for d in slot_states]
    g_by_t = []
    n_by_t = []
    for d in slot_states:
        scores = [a.ref.score_std_and_near15(s, du) for s, du in zip(g, d)]
        g_by_t.append(float(100.0 * np.mean([u for u, _ in scores])))
        n_by_t.append(float(100.0 * np.mean([v for _, v in scores if v is not None])))

    # Baseline (before slot 0) metrics when 0 slots finish within budget
    empty_d = a.empty(g)[0]
    u_empty = float(100.0 * utility(tab, empty_d))
    s_empty = [a.ref.score_std_and_near15(s, du) for s, du in zip(g, empty_d)]
    g_empty = float(100.0 * np.mean([u for u, _ in s_empty]))
    n_empty = float(100.0 * np.mean([v for _, v in s_empty if v is not None]))

    return dict(
        sc=g[0]['sc'], fr=g[0]['fr'], seed=seed, n_veh=len(g),
        slot_ms=slot_ms,
        slot_rx=slot_rx,
        u_by_t=u_by_t, g_by_t=g_by_t, n_by_t=n_by_t,
        u_empty=u_empty, g_empty=g_empty, n_empty=n_empty,
        req_cars=[r['car'] for r in req],
        req_events=req_events,
    )


def aggregate_budget(episodes, timing_model, budget):
    tot_req = 0
    delivered = 0
    timeout_late = 0
    decode_failed = 0
    frag_incomplete = 0
    unscheduled = 0

    tot_cars_with_req = 0
    cars_all_deliv = 0

    u_list, g_list, n_list = [], [], []
    eff_c_sum = eff_p_sum = 0.0
    dual_rx_slots = 0
    act_slots_within = 0
    deliv_delays = []

    for ep in episodes:
        # Cumulative completion time per slot t=0..4
        if timing_model == 'air_only':
            cum = [(t + 1) * T_SLOT_MS for t in range(5)]
        else:
            cum = []
            acc = 0.0
            for t in range(5):
                acc += ep['slot_ms'][t] + T_SLOT_MS
                cum.append(acc)

        # Last slot that completes within budget B
        valid_ts = [t for t in range(5) if cum[t] <= budget]
        if valid_ts:
            last_t = valid_ts[-1]
            u_list.append(ep['u_by_t'][last_t])
            g_list.append(ep['g_by_t'][last_t])
            n_list.append(ep['n_by_t'][last_t])
            for t in valid_ts:
                sc_, sp_, ec_, ep_, rc_, rp_ = ep['slot_rx'][t]
                eff_c_sum += ec_
                eff_p_sum += ep_
                if ep['slot_ms'][t] > 0:
                    act_slots_within += 1
                    if rc_ > 0 and rp_ > 0:
                        dual_rx_slots += 1
        else:
            last_t = -1
            u_list.append(ep['u_empty'])
            g_list.append(ep['g_empty'])
            n_list.append(ep['n_empty'])

        by_car = collections.defaultdict(list)
        for car, rec in zip(ep['req_cars'], ep['req_events']):
            tot_req += 1
            fd = rec['first_done_t']
            if fd is not None and fd <= last_t:
                delivered += 1
                deliv_delays.append(cum[fd])
                by_car[car].append(True)
            else:
                by_car[car].append(False)
                # Mutually exclusive failure attribution
                if fd is not None and fd > last_t:
                    timeout_late += 1
                else:
                    att_in = [t for t in rec['attempted_in_t'] if t <= last_t]
                    df_in = [t for t in rec['decode_fail_in_t'] if t <= last_t]
                    pt_in = [t for t in rec['partial_in_t'] if t <= last_t]
                    if df_in:
                        decode_failed += 1
                    elif pt_in:
                        frag_incomplete += 1
                    elif not att_in:
                        unscheduled += 1
                    else:
                        decode_failed += 1

        for car, oks in by_car.items():
            tot_cars_with_req += 1
            if all(oks):
                cars_all_deliv += 1

    assert delivered + timeout_late + decode_failed + frag_incomplete + unscheduled == tot_req
    crit_rate = 100.0 * delivered / max(tot_req, 1)
    p_vio = 100.0 - crit_rate
    car_all = 100.0 * cars_all_deliv / max(tot_cars_with_req, 1)
    peff = 100.0 * eff_p_sum / max(eff_c_sum + eff_p_sum, 1.0)
    d_mean = float(np.mean(deliv_delays)) if deliv_delays else None
    d_p50 = float(np.percentile(deliv_delays, 50)) if deliv_delays else None
    d_p95 = float(np.percentile(deliv_delays, 95)) if deliv_delays else None
    return dict(
        budget_ms=budget,
        timing_model=timing_model,
        tot_req=tot_req,
        delivered=delivered,
        crit_deliv_pct=crit_rate,
        p_vio_pct=p_vio,
        per_car_all_crit_pct=car_all,
        u=float(np.mean(u_list)),
        giou=float(np.mean(g_list)),
        niou=float(np.mean(n_list)),
        peff_pct=peff,
        dual_rx_slots=dual_rx_slots,
        act_slots_within=act_slots_within,
        delay_mean_ms=d_mean,
        delay_p50_ms=d_p50,
        delay_p95_ms=d_p95,
        incomplete_pct=p_vio,
        attribution=dict(
            timeout_late=timeout_late,
            decode_failed=decode_failed,
            fragment_incomplete=frag_incomplete,
            unscheduled=unscheduled,
        ),
    )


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

    # Warmup every vehicle count
    warm = set()
    for g in dev_gs:
        if len(g) not in warm:
            sl = a.slots(g)
            a.encode(model, g)
            req = requests(g)[0]
            for j in jobs:
                trace_episode_fast(g, sl, model, *j[1:], req)
            warm.add(len(g))

    # Interleaved collection on all 105 dev snapshots (21 scenes x 5 frames)
    by_method = collections.defaultdict(list)
    rng = np.random.default_rng(202630)
    t0 = time.time()
    for n, ix in enumerate(rng.permutation(len(dev_gs))):
        g = dev_gs[ix]
        sl = a.slots(g)
        a.encode(model, g)
        req = requests(g)[0]
        for j in rng.permutation(len(jobs)):
            name, kind, net, seed, K, arm_r = jobs[j]
            ep = trace_episode_fast(g, sl, model, kind, net, seed, K, arm_r, req)
            by_method[name].append(ep)
        if (n + 1) % 35 == 0 or (n + 1) == len(dev_gs):
            print(f'traced {n+1}/{len(dev_gs)} dev snapshots ({time.time()-t0:.1f}s)', flush=True)

    methods = ('Common', 'heur95_K5r', 'RSMA', 'bc_K5r', 'pair_v2_K5r')
    results = {}
    for tm in ('air_only', 'serial_cpu_air'):
        results[tm] = {}
        for B in BUDGETS:
            results[tm][str(int(B))] = {}
            print(f'\n=== {tm} | Budget B = {int(B)} ms ===', flush=True)
            for name in methods:
                agg = aggregate_budget(by_method[name], tm, B)
                results[tm][str(int(B))][name] = agg
                dp = f"{agg['delay_mean_ms']:.2f}/{agg['delay_p50_ms']:.2f}/{agg['delay_p95_ms']:.2f}" if agg['delay_mean_ms'] is not None else '—/—/—'
                att = agg['attribution']
                print(
                    f"  {name:12s} | crit={agg['crit_deliv_pct']:6.2f}% carAll={agg['per_car_all_crit_pct']:6.2f}% "
                    f"Pvio={agg['p_vio_pct']:5.2f}% | U={agg['u']:.4f} gIoU={agg['giou']:.2f}% nIoU={agg['niou']:.2f}% "
                    f"| pEff={agg['peff_pct']:5.2f}% dRX={agg['dual_rx_slots']:4d} | delay={dp} "
                    f"| fail(to/df/fg/un)=({att['timeout_late']}/{att['decode_failed']}/{att['fragment_incomplete']}/{att['unscheduled']})",
                    flush=True,
                )

    dv.save(OUT / 'summary.json', dict(t_slot_ms=T_SLOT_MS, budgets=list(BUDGETS), results=results))

    lines = [
        '# Step 3A：计算时延感知的关键业务评价（开发集 105 快照，`lexico_s5` 零重训）',
        '',
        '- 全部 5 种方法均采用 Step 2.5 已通过严格等价性审计的加速版 `lexico_s5`。',
        '- 两套时间口径：**纯空口**（`T_slot = 1.0 ms`） vs **串行 CPU+空口**（逐槽实测单线程 CPU 耗时累加）。',
        '- 预算 `5 / 10 / 20 / 50 ms` 仅为敏感性分析，不直接宣称符合某项标准。未完成任务一律不计为成功交付。',
        '',
    ]
    for tm in ('serial_cpu_air', 'air_only'):
        lines.extend([f'## 时间口径：`{tm}`', ''])
        for B in BUDGETS:
            lines.extend([
                f'### 预算 B = {int(B)} ms', '',
                '| 方法 | 关键交付率 | 逐车收齐率 | `P_vio` | `U` | 全局 / 近场 IoU | `pEff` | 双收槽 | 完成时延 均/P50/P95 (ms) | 归因 (超时/解败/残片/未调) |',
                '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
            ])
            for name in methods:
                ag = results[tm][str(int(B))][name]
                dp = f"{ag['delay_mean_ms']:.2f}/{ag['delay_p50_ms']:.2f}/{ag['delay_p95_ms']:.2f}" if ag['delay_mean_ms'] is not None else '—'
                att = ag['attribution']
                lines.append(
                    f"| {name} | {ag['crit_deliv_pct']:.2f}% | {ag['per_car_all_crit_pct']:.2f}% | "
                    f"{ag['p_vio_pct']:.2f}% | {ag['u']:.4f} | {ag['giou']:.2f}% / {ag['niou']:.2f}% | "
                    f"{ag['peff_pct']:.2f}% | {ag['dual_rx_slots']} | {dp} | "
                    f"{att['timeout_late']}/{att['decode_failed']}/{att['fragment_incomplete']}/{att['unscheduled']} |"
                )
            lines.append('')
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Saved {OUT / "summary.json"} and {OUT / "report.md"}', flush=True)


if __name__ == '__main__':
    l, n, p = dv.single()
    with l, n, p:
        run()
