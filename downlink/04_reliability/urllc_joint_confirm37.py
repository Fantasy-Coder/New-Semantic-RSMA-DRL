"""Full HOLDOUT37 (37 scenes x 5 frames = 185 snaps, 6 frozen seeds) URLLC joint confirmation.

Reuses the exact audited urllc_joint_dev6 logic and helper functions:
  - Strictly NO retraining, NO physics/reward/budget edits, NO modification to frozen files.
  - Hard-asserts frozen PT, N, RES via dev6.single().
  - Verifies SHA-256 hashes of all 6 frozen pair_v2 weights against dev6/manifest.json.
  - Evaluates Common, heur95, and frozen pair_v2_K5r (seeds 0..5) across SS / SF / FF.
  - Computes analytical Polyanskiy 2nd-order residual BLER (eps_actual) per packet for SF/FF
    without altering decoding decisions.
  - Runs 3 interleaved timing rounds on single-thread CPU and writes independent artifacts to
    downlink/audit/urllc_joint_confirm37/{raw.json.gz,summary.json,report.md}.

Run: python -u -B -m downlink.urllc_joint_confirm37
"""
import gzip
import json
import math

import numpy as np
from scipy.stats import t as student_t

from . import dev6 as d, urllc_joint_dev6 as u6
from .deadline3_report import measure
from .unified_final37 import load_unified_holdout37

a = d.a
OUT = a.OUT / 'urllc_joint_confirm37'
ARMS = u6.ARMS


def paired_ci(sc_x, sc_y, expected_n=37):
    keys = sorted(set(sc_x) & set(sc_y))
    assert len(keys) == expected_n, (len(keys), expected_n)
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
        '# 37 留出场景 URLLC 联合确认（37 场景 × 5 帧 = 185 快照，6 冻结种子）',
        '',
        '- 物理层：`PT=0.0022606977883586218 W`，`N=5.6920997883030825e-15 W`，`RES=1e-4`，`n=144`，单槽总错误预算 `1e-5`。',
        '- 范围：37 个留出场景 × 5 帧 = 185 快照，`Common` / `heur95` / 冻结 `pair_v2_K5r`（种子 `0..5`），全部启用末槽保护 `lexico_s5`。未重训、未修改冻结权重。',
        '- 三轮交错计时下，除 `slot_ms` 外全部指标（效用、比特、需求、首次完成时刻与 BLER）逐轮严格一致。',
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
            assert len(es) == 185 * n_seeds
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

            sc_u, sc_ad, sc_s10 = {}, {}, {}
            for e, ms in es:
                sc = e['sc']
                sc_u.setdefault(sc, []).append(float(np.mean(e['u_by_t'])))
                done = [1.0 if r['first_done_t'] is not None else 0.0 for r in e['req_events']]
                if done:
                    sc_ad.setdefault(sc, []).extend(done)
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

    comparisons = [
        ('Common/FF - Common/SF', ('Common', 'FF'), ('Common', 'SF')),
        ('heur95/FF - heur95/SF', ('heur95', 'FF'), ('heur95', 'SF')),
        ('K5r/FF - K5r/SF', ('K5r', 'FF'), ('K5r', 'SF')),
        ('K5r/FF - K5r/SS', ('K5r', 'FF'), ('K5r', 'SS')),
        ('K5r/FF - heur95/FF', ('K5r', 'FF'), ('heur95', 'FF')),
        ('K5r/FF - Common/FF', ('K5r', 'FF'), ('Common', 'FF')),
    ]
    paired = {}
    lines += ['', '## 3. 37 场景等权配对检验（先聚合帧与种子，不把种子当独立场景）', '',
              '| 对比 | 五槽 100J Δ (95% CI, W/T/L) | 空口交付 Δpp (95% CI, W/T/L) | 10 ms 串行交付 Δpp (95% CI, W/T/L) |',
              '| :--- | :--- | :--- | :--- |']
    for label, kx, ky in comparisons:
        cu = paired_ci(scene_u5[kx], scene_u5[ky], 37)
        ca = paired_ci(scene_air_deliv[kx], scene_air_deliv[ky], 37)
        cs = paired_ci(scene_s10_deliv[kx], scene_s10_deliv[ky], 37)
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
        '- `K5r` 6 种子共享同一批需求（37 场景配对检验仅使用 37 个独立场景作为统计单元）。',
        '- 即使 `FF` 五槽交付接近或达到 100%，其残余误块率仅为二阶复 AWGN 正态近似分析值，未实测信道编码器 BLER，也不构成端到端 `99.999% / < 1 ms` URLLC 认证。',
        '- `serial` 仅包含单线程 CPU 墙钟时间与每槽 1 ms 空口时间，不含传感、检测、反馈、实际译码、系统排队及计算引起的 CSI 老化。',
    ]

    result['paired_37scene'] = paired
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'raw.json.gz').exists(), 'Refusing to overwrite existing raw.json.gz'
    assert a.ar.phy.PT == a.PT and a.ar.N == a.NOISE and a.RES == 1e-4

    model, _m4, groups, ids = load_unified_holdout37()
    assert len(groups) == 185 and len(ids) == 37, (len(groups), len(ids))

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

    for g in groups:
        a.encode(model, g)
    cases = [(g, a.slots(g)) for g in groups]

    # Warmup
    for job in jobs:
        for arm in ARMS:
            u6.replay(model, *cases[0], job, arm)

    tasks = [(i, j, arm) for i in range(len(cases)) for j in range(len(jobs)) for arm in ARMS]
    rng = np.random.default_rng(202637)
    data = {}
    for rep in range(3):
        for ix in rng.permutation(len(tasks)):
            i, j, arm = tasks[ix]
            ep = u6.replay(model, *cases[i], jobs[j], arm)
            ms = ep.pop('slot_ms')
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
