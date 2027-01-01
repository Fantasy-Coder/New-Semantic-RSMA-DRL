"""Full DEV (21 scenes x 5 frames = 105 snaps, 6 frozen seeds) URLLC joint evaluation.

Reuses the audited urllc_joint_dev prototype:
  - Strictly NO retraining, NO physics/reward/budget edits, NO holdout37 access.
  - Hard-asserts frozen PT, N, RES via dev6.single().
  - Verifies SHA-256 hashes of all 6 frozen pair_v2 weights against dev6/manifest.json.
  - Reconciles every SS episode slot-by-slot against deadline3/events.json.gz.
  - Adds analytical Polyanskiy 2nd-order residual BLER (eps_actual) per packet for SF/FF
    without altering decoding decisions.
  - Runs 3 interleaved timing rounds on single-thread CPU and writes independent artifacts to
    downlink/audit/urllc_joint_dev6/{raw.json.gz,summary.json,report.md}.

Run: python -B -m downlink.urllc_joint_dev6
"""
import gzip
import json
import math
from unittest.mock import patch

import numpy as np
from scipy.stats import t as student_t

from . import dev6 as d, stage25_equiv_audit as eq, fbl_reval_dev as f
from .deadline3_report import load as d3_load, measure
from .qos_requests import requests

a = d.a
OUT = a.OUT / 'urllc_joint_dev6'
ARMS = ['SS', 'SF', 'FF']
N_USES = f.N_USES
EPS_TARGET = f.EPS_TOTAL
LN2 = math.log(2.0)
SQRT2 = math.sqrt(2.0)


def actual_bler_bits(shannon_bits, pkt_bits, n_uses=N_USES):
    """Polyanskiy 2nd-order normal approximation packet BLER given Shannon block capacity."""
    if pkt_bits <= 0:
        return 0.0
    if shannon_bits <= 0.0:
        return 1.0
    disp = max(0.0, 1.0 - math.pow(2.0, -2.0 * float(shannon_bits) / n_uses))
    if disp <= 1e-18:
        return 0.0 if pkt_bits <= shannon_bits else 1.0
    sigma = math.sqrt(n_uses * disp) / LN2
    z = (float(shannon_bits) - float(pkt_bits)) / sigma
    return float(0.5 * math.erfc(z / SQRT2))


def replay(model, g, slots, job, arm):
    req = requests(g)[0]
    events = {
        (r['car'], r['obj']): dict(
            first_done_t=None,
            attempted_in_t=[],
            decode_fail_in_t=[],
            partial_in_t=[],
        )
        for r in req
    }
    assert len(events) == len(req)
    checks = []
    # Track analytical residual BLER for packets that PASS threshold in SF/FF
    # Tuple: [n_pass_c, sum_bler_c, max_bler_c, n_pass_p, sum_bler_p, max_bler_p, n_gt_tgt_pass]
    bler_stats = []
    select, make = a.select, eq.q.make_lexico_selector

    def caps(cs):
        return f.fbl_cap_cands(cs, len(g)) if arm == 'FF' else cs

    def normal(group, state, pol, cs):
        return select(group, state, pol, caps(cs))

    def factory(*args):
        lex = make(*args)
        return lambda group, state, cs, *rest: lex(group, state, caps(cs), *rest)

    def receive(st, ledger, act, pol, w, G, t):
        if act is None:
            checks.append([0, 0, 0, 0])
            bler_stats.append([0, 0.0, 0.0, 0, 0.0, 0.0, 0])
            return st, ledger, {}
        packets = act[1]
        c = packets[0][0]
        users = {item[0] for _, items, _ in packets for item in items}
        private = {items[0][0]: size for size, items, common in packets if size and not common}
        n = int(c > 0) * len(users) + len(private)
        shannon_rate = a.ar.rates(G[None], w[None], a.RES)[0, 0]
        rate = f.fbl_transform(shannon_rate, n) if arm != 'SS' else shannon_rate
        checks.append([
            sum(c <= rate[u, 0] for u in users) if c else 0,
            n - len(private),
            sum(c <= rate[u, 0] and b <= rate[u, 1] for u, b in private.items()),
            len(private),
        ])
        if arm != 'SS':
            ev_budget = EPS_TARGET / n if n > 0 else EPS_TARGET
            nc = np_ = gt_tgt = 0
            sc = sp = mc = mp = 0.0
            if c > 0:
                for u in users:
                    if c <= rate[u, 0]:
                        bl = actual_bler_bits(shannon_rate[u, 0], c)
                        nc += 1
                        sc += bl
                        if bl > mc:
                            mc = bl
                        if bl > ev_budget * (1.0 + 1e-6):
                            gt_tgt += 1
            for u, b in private.items():
                if c <= rate[u, 0] and b <= rate[u, 1]:
                    bl = actual_bler_bits(shannon_rate[u, 1], b)
                    np_ += 1
                    sp += bl
                    if bl > mp:
                        mp = bl
                    if bl > ev_budget * (1.0 + 1e-6):
                        gt_tgt += 1
            bler_stats.append([nc, sc, mc, np_, sp, mp, gt_tgt])
        else:
            bler_stats.append([0, 0.0, 0.0, 0, 0.0, 0.0, 0])

        after, led, info = a.ref.step_rsma_ledger(st, packets, rate, ledger, t)
        for size, items, common in packets:
            for u, k, j, take, left in items:
                rec = events.get((u, k))
                if rec is None or rec['first_done_t'] is not None:
                    continue
                rec['attempted_in_t'].append(t)
                if c > rate[u, 0] or (not common and size > rate[u, 1]):
                    rec['decode_fail_in_t'].append(t)
                elif take < left:
                    rec['partial_in_t'].append(t)
        for (u, k), rec in events.items():
            if rec['first_done_t'] is None and after[0][u].get(k, 0):
                assert t in rec['attempted_in_t']
                rec['first_done_t'] = t
        return after, led, info

    with (
        patch.object(a, 'select', normal),
        patch.object(eq.q, 'make_lexico_selector', factory),
        patch.object(a, 'apply', receive),
    ):
        rows = eq.episode_lexico_fast(g, slots, model, *job[1:], set(events), 'lexico_s5')
    assert len(rows) == len(checks) == len(bler_stats) == 5
    local = [a.ref.score_std_and_near15(s, {}) for s in g]
    return dict(
        sc=g[0]['sc'],
        fr=g[0]['fr'],
        method=job[0],
        seed=job[3],
        arm=arm,
        checks=checks,
        bler=bler_stats,
        req_cars=[u for u, k in events],
        objects=[k for u, k in events],
        req_events=list(events.values()),
        u_empty=0.0,
        g_empty=100.0 * np.mean([x for x, y in local]),
        n_empty=100.0 * np.mean([y for x, y in local if y is not None]),
        u_by_t=[r[5] for r in rows],
        g_by_t=[r[6] for r in rows],
        n_by_t=[r[7] for r in rows],
        slot_ms=[r[8] for r in rows],
        slot_rx=[r[10:16] for r in rows],
    )


def paired_ci(sc_x, sc_y):
    keys = sorted(set(sc_x) & set(sc_y))
    assert len(keys) == 21
    diffs = np.array([sc_x[k] - sc_y[k] for k in keys], dtype=float)
    n = len(diffs)
    m = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    hw = float(student_t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if sd > 0 else 0.0
    w = int(np.sum(diffs > 1e-12))
    ti = int(np.sum(np.abs(diffs) <= 1e-12))
    l = int(np.sum(diffs < -1e-12))
    return dict(mean=m, lo=m - hw, hi=m + hw, wtl=[w, ti, l])


def summarize_from_raw(raw):
    by_key = {}
    for e, ms in raw['episodes']:
        by_key.setdefault((e['method'], e['arm']), []).append((e, ms))

    lines = [
        '# 完整开发集 URLLC 联合评价（21 场景 × 5 帧 = 105 快照，6 冻结种子）',
        '',
        '- 物理层：`PT=0.0022606977883586218 W`，`N=5.6920997883030825e-15 W`，`RES=1e-4`，`n=144`，单槽总错误预算 `1e-5`。',
        '- 范围：开发集 105 快照，`Common` / `heur95` / 冻结 `pair_v2_K5r`（种子 `0..5`），全部启用末槽保护 `lexico_s5`。未重训、未接触 37 留出场景。',
        '- `SS` 已逐快照、逐种子、逐槽对齐 `deadline3/events.json.gz`（效用、比特、需求与首次完成时刻零差异）。',
        '- `bler` 为二阶正态近似下**通过门限包**的分析型残余误块率（`sum_bler` 为期望残余误块总数，未做破坏性抽样）。',
        '',
        '## 1. 纯空口五槽基准与物理层解码通过率',
        '',
        '| 策略 | 口径 | 成功 / 总数 | 违约 % | 全收 % | 五槽 100J | 公/私通过 % | 双发/双收槽 | 私有有效 % | 通过包期望残余误块 (C/P) | 通过包最大 BLER (C/P) | 活跃 P50/P95 ms |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    detail = [
        '| 策略 | 口径 | 预算 ms | 按时 %（三轮范围） | 违约 % | 截止效用 | 成功均时 ms | 四类归因 (轮0: 超时/译码/残片/未排) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]

    result = {}
    scene_u5 = {}
    scene_air_deliv = {}
    scene_s10_deliv = {}

    for method in ['Common', 'heur95', 'K5r']:
        for arm in ARMS:
            es = by_key[(method, arm)]
            n_seeds = 6 if method == 'K5r' else 1
            assert len(es) == 105 * n_seeds
            runs = [[dict(e, slot_ms=ms[r]) for e, ms in es] for r in range(3)]
            v = measure(runs[0], 5, 0)
            slots = [r for e in runs[0] for r in e['slot_rx']]
            n_act = sum(t > 0 for e in runs[0] for t in e['slot_ms'])
            rx = sum(r[4] > 0 and r[5] > 0 for r in slots)
            assert rx <= v['dual_tx'] <= n_act
            tot_eff = sum(r[2] + r[3] for r in slots)
            v.update(
                act_slots_within=n_act,
                dual_rx_slots=rx,
                tx_pct=100.0 * v['dual_tx'] / n_act if n_act else 0.0,
                rx_pct=100.0 * rx / n_act if n_act else 0.0,
                peff_pct=100.0 * sum(r[3] for r in slots) / tot_eff if tot_eff else 0.0,
            )
            ck = np.sum([e['checks'] for e, ms in es], axis=(0, 1))
            cp = '/'.join(f'{100.0 * x / y:.2f}' if y else '—' for x, y in zip(ck[::2], ck[1::2]))
            bl = np.array([row for e, ms in es for row in e['bler']], dtype=float)
            bl_summary = dict(
                n_pass_c=int(bl[:, 0].sum()),
                sum_bler_c=float(bl[:, 1].sum()),
                max_bler_c=float(bl[:, 2].max()),
                n_pass_p=int(bl[:, 3].sum()),
                sum_bler_p=float(bl[:, 4].sum()),
                max_bler_p=float(bl[:, 5].max()),
                n_gt_tgt_pass=int(bl[:, 6].sum()),
            )
            timing = np.percentile([x for e, ms in es for m in ms for x in m if x > 0], [50, 95]).tolist()

            # Scene-level aggregation (average over frames & seeds inside each scene)
            sc_u = {}
            sc_ad = {}
            sc_s10 = {}
            for e, ms in es:
                sc = e['sc']
                sc_u.setdefault(sc, []).append(float(np.mean(e['u_by_t'])))
                done = [1.0 if r['first_done_t'] is not None else 0.0 for r in e['req_events']]
                if done:
                    sc_ad.setdefault(sc, []).extend(done)
                # 10 ms serial across 3 rounds
                for r_idx in range(3):
                    t_acc = 0.0
                    slot_t = []
                    for dt_cpu in ms[r_idx]:
                        t_acc += dt_cpu + 1.0
                        slot_t.append(t_acc)
                    for ev_rec in e['req_events']:
                        ft = ev_rec['first_done_t']
                        ok10 = 1.0 if (ft is not None and slot_t[ft] <= 10.0) else 0.0
                        sc_s10.setdefault(sc, []).append(ok10)
            scene_u5[(method, arm)] = {k: float(np.mean(vals)) for k, vals in sc_u.items()}
            scene_air_deliv[(method, arm)] = {k: 100.0 * float(np.mean(vals)) for k, vals in sc_ad.items()}
            scene_s10_deliv[(method, arm)] = {k: 100.0 * float(np.mean(vals)) for k, vals in sc_s10.items()}

            entry = dict(air=v, checks=ck.tolist(), bler=bl_summary, cpu=timing, serial={})
            result[f'{method}/{arm}'] = entry
            bl_str = (
                f"{bl_summary['sum_bler_c']:.2e}/{bl_summary['sum_bler_p']:.2e}"
                if arm != 'SS'
                else '—'
            )
            bl_max_str = (
                f"{bl_summary['max_bler_c']:.2e}/{bl_summary['max_bler_p']:.2e}"
                if arm != 'SS'
                else '—'
            )
            lines.append(
                f"| {method} | {arm} | {v['delivered']}/{v['tot_req']} | {v['p_vio_pct']:.2f} | "
                f"{v['per_car_all_crit_pct']:.2f} | {v['u5']:.4f} | {cp} | "
                f"{v['dual_tx']}/{v['dual_rx_slots']} | {v['peff_pct']:.2f} | {bl_str} | {bl_max_str} | "
                f"{timing[0]:.2f}/{timing[1]:.2f} |"
            )

            for b in [5, 10, 20, 50]:
                vals = [measure(run, b, 1) for run in runs]
                entry['serial'][b] = vals
                rates = [x['crit_deliv_pct'] for x in vals]
                assert max(rates) <= v['crit_deliv_pct'] + 1e-9
                delay = [x['delay_mean_ms'] for x in vals if x['delivered']]
                att0 = vals[0]['attribution']
                att_str = f"{att0['timeout_late']}/{att0['decode_failed']}/{att0['fragment_incomplete']}/{att0['unscheduled']}"
                detail.append(
                    f"| {method} | {arm} | {b} | {np.mean(rates):.2f} ({min(rates):.2f}–{max(rates):.2f}) | "
                    f"{100.0 - np.mean(rates):.2f} | {np.mean([x['u'] for x in vals]):.4f} | "
                    f"{np.mean(delay):.2f} | {att_str} |"
                )

    lines += ['', '## 2. 串行 CPU + 空口截止时间评价（三轮交错）', ''] + detail

    # Paired 21-scene CIs
    comparisons = [
        ('Common/FF - Common/SF', ('Common', 'FF'), ('Common', 'SF')),
        ('heur95/FF - heur95/SF', ('heur95', 'FF'), ('heur95', 'SF')),
        ('K5r/FF - K5r/SF', ('K5r', 'FF'), ('K5r', 'SF')),
        ('K5r/FF - K5r/SS', ('K5r', 'FF'), ('K5r', 'SS')),
        ('K5r/FF - heur95/FF', ('K5r', 'FF'), ('heur95', 'FF')),
        ('K5r/FF - Common/FF', ('K5r', 'FF'), ('Common', 'FF')),
    ]
    paired = {}
    lines += ['', '## 3. 21 场景等权配对检验（先聚合帧与种子，不把种子当独立场景）', '',
              '| 对比 | 五槽 100J Δ (95% CI, W/T/L) | 空口交付 Δpp (95% CI, W/T/L) | 10 ms 串行交付 Δpp (95% CI, W/T/L) |',
              '| :--- | :--- | :--- | :--- |']
    for label, kx, ky in comparisons:
        cu = paired_ci(scene_u5[kx], scene_u5[ky])
        ca = paired_ci(scene_air_deliv[kx], scene_air_deliv[ky])
        cs = paired_ci(scene_s10_deliv[kx], scene_s10_deliv[ky])
        paired[label] = dict(u5=cu, air_deliv_pp=ca, s10_deliv_pp=cs)
        lines.append(
            f"| {label} | {cu['mean']:+.4f} [{cu['lo']:+.4f}, {cu['hi']:+.4f}] {cu['wtl']} | "
            f"{ca['mean']:+.2f} [{ca['lo']:+.2f}, {ca['hi']:+.2f}] {ca['wtl']} | "
            f"{cs['mean']:+.2f} [{cs['lo']:+.2f}, {cs['hi']:+.2f}] {cs['wtl']} |"
        )

    lines += [
        '',
        '## 4. 边界说明',
        '',
        '- `K5r` 6 种子共享同一批需求（每种子 1,434 项需求，合计 8,604 项重复统计），场景配对检验仅使用 21 个独立场景。',
        '- 即使 `FF` 五槽交付接近或达到 100%，其残余误块率仅为二阶复 AWGN 正态近似分析值，未实测信道编码器 BLER，也不构成端到端 `99.999% / < 1 ms` URLLC 认证。',
        '- `serial` 仅包含单线程 CPU 墙钟时间与每槽 1 ms 空口时间，不含传感、检测、反馈、实际译码、系统排队及计算引起的 CSI 老化。',
    ]

    result['paired_21scene'] = paired
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'raw.json.gz').exists(), 'Refusing to overwrite existing raw.json.gz'
    assert a.ar.phy.PT == a.PT and a.ar.N == a.NOISE and a.RES == 1e-4
    model, groups = d.dev()
    assert len(groups) == 105

    manifest = d.read(d.D / 'manifest.json')['weights']
    w_paths = {i: p for kind, i, p in d.paths() if kind == 'pair_v2'}
    hashes = {}
    jobs = [
        ('Common', 'Common', None, -1, 1, 0),
        ('heur95', 'heur95', None, -1, 5, 1),
    ]
    for seed in range(6):
        p = w_paths[seed]
        sha = d.digest(p)
        assert sha == manifest[p.relative_to(a.OUT).as_posix()]
        hashes[f'pair_v2_{seed}'] = sha
        jobs.append(('K5r', 'pair_v2', d.network(p), seed, 5, 1))

    old = {
        (e['sc'], e['fr'], e['method'], e['seed']): e
        for e in d3_load('events.json.gz')
        if e['method'] in ('Common', 'heur95', 'K5r') and e['seed'] in (-1, 0, 1, 2, 3, 4, 5)
    }

    for g in groups:
        a.encode(model, g)
    cases = [(g, a.slots(g)) for g in groups]

    # Warmup
    for job in jobs:
        for arm in ARMS:
            replay(model, *cases[0], job, arm)

    tasks = [(i, j, arm) for i in range(len(cases)) for j in range(len(jobs)) for arm in ARMS]
    rng = np.random.default_rng(202631)
    data = {}
    for rep in range(3):
        for ix in rng.permutation(len(tasks)):
            i, j, arm = tasks[ix]
            ep = replay(model, *cases[i], jobs[j], arm)
            ms = ep.pop('slot_ms')
            if arm == 'SS':
                ref = old[(ep['sc'], ep['fr'], ep['method'], ep['seed'])]
                for key in ['u_by_t', 'slot_rx', 'objects', 'req_cars']:
                    assert ep[key] == ref[key], (ep['sc'], ep['fr'], ep['method'], ep['seed'], key)
                assert [r['first_done_t'] for r in ep['req_events']] == [
                    r['first_done_t'] for r in ref['req_events']
                ]
            if rep == 0:
                data[ix] = (ep, [])
            else:
                assert data[ix][0] == ep
            data[ix][1].append(ms)
        print(f'verified round {rep} ({len(tasks)} episodes)', flush=True)

    raw = dict(hashes=hashes, episodes=list(data.values()))
    with gzip.open(OUT / 'raw.json.gz', 'xt', encoding='utf8') as fp:
        json.dump(raw, fp, default=lambda v: v.item(), allow_nan=False)
    summarize_from_raw(raw)
    print('Done ->', OUT / 'report.md', flush=True)


if __name__ == '__main__':
    l, n, p = d.single()
    with l, n, p:
        main()
