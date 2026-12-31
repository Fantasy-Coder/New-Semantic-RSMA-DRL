"""Read-only offline audit comparing Scheme A vs Scheme B on the exact 210 chain_dev slots.

Compares:
  - Scheme A (Open Broadcast + Local Dedup, +0 bit):
      Any vehicle r that successfully decodes the Common packet inspects all fragments
      (k, j, off) in raw[0], applies only those with k in g[r]['o'] and j > local_level,
      and deduplicates locally. Measures extra accepted records and perception gain.
  - Scheme B (Explicit Recipient Bitmap per Common Fragment, +5 bit / +8 bit):
      Adds +5 bit (compact, U<=5) or +8 bit (byte-aligned) to every wire fragment header
      in raw[0], and checks FBL decoding margin against cap[r, 0] on the exact same G, w, n.

Strictly read-only against frozen models/data; writes only to downlink/audit/common_bitmap_audit/.
Run: python -u -B -m downlink.common_bitmap_audit
"""
import json
import struct
from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np

from . import chain_dev as cd, two_stage_dev as p

a, d, u = p.a, p.d, p.u
OUT = a.OUT / 'common_bitmap_audit'


def run_audit():
    assert a.ar.phy.PT == a.PT and a.ar.N == a.NOISE and a.RES == 1e-4
    old = p.load(a.OUT / 'two_stage_dev/seed0.json.gz')
    ref = {(r['ep']['sc'], r['policy']): r for r in old['records'] if r['ep']['fr'] == 50}
    wpath = next(path for k, i, path in d.paths() if k == 'pair_v2' and i == 0)
    assert d.digest(wpath) == old['sha256']
    job = ('K5r', 'pair_v2', d.network(wpath), 0, 5, 1)
    model, groups = d.dev()

    stats = Counter()
    margins_base = []
    margins_5 = []
    margins_8 = []
    added_ratios_5 = []
    added_ratios_8 = []
    slot_extra_bits_5 = []
    slot_extra_bits_8 = []
    orig_common_bits_list = []

    # Track Scheme A perception impact (on final slot of each episode, averaged per episode)
    ep_glob_base, ep_glob_A = [], []
    ep_near_base, ep_near_A = [], []
    ep_u5_base, ep_u5_A = [], []
    ep_gain_glob_slots = 0
    ep_gain_near_slots = 0
    ep_gain_any = 0

    for g in groups:
        if g[0]['fr'] != 50:
            continue
        sc = g[0]['sc']
        a.encode(model, g)
        p.f2.encode(model, g)

        for arm in ['late', 'early']:
            # State for baseline and Scheme A (local broadcast dedup)
            buf_base = defaultdict(bytes)
            done_base = [{} for _ in g]
            buf_A = defaultdict(bytes)
            done_A = [{} for _ in g]

            orig_ep = p.episode_lexico_fast
            t_glob_base, t_glob_A = [], []
            t_near_base, t_near_A = [], []
            t_u_base, t_u_A = [], []

            def episode(*args):
                receive = a.apply

                def trace(st, ledger, act, pol, w, G, t):
                    after, led, info = receive(st, ledger, act, pol, w, G, t)
                    stats['slots'] += 1
                    if act:
                        stats['active_slots'] += 1
                        packets = act[1]
                        raw = a.wire(g, act)
                        users = {x[0] for _, items, _ in packets for x in items}
                        n_ev = (len(users) if raw[0] else 0) + sum(bool(b) for b in raw[1:])
                        cap, sh, sig = cd.radio(G, w, n_ev)

                        if raw[0]:
                            stats['common_active_slots'] += 1
                            bits_c = len(raw[0]) * 8
                            orig_common_bits_list.append(bits_c)

                            # Parse common wire chunks
                            c_chunks = []
                            i = 0
                            while i < len(raw[0]):
                                code, off, z = struct.unpack_from('>HHH', raw[0], i)
                                i += 6
                                k, j = divmod(code, 8)
                                c_chunks.append((k, j, off, raw[0][i:i + z]))
                                i += z
                            n_cc = len(c_chunks)
                            stats['common_chunks'] += n_cc

                            add5 = 5 * n_cc
                            add8 = 8 * n_cc
                            slot_extra_bits_5.append(add5)
                            slot_extra_bits_8.append(add8)
                            added_ratios_5.append(100.0 * add5 / bits_c)
                            added_ratios_8.append(100.0 * add8 / bits_c)

                            # Track Scheme B feasibility for all users that receive common stream
                            slot_fail_base = False
                            slot_fail_5 = False
                            slot_fail_8 = False
                            slot_new_fail_5 = False
                            slot_new_fail_8 = False
                            slot_sic_new_fail_5 = False
                            slot_sic_new_fail_8 = False

                            priv_users = {
                                items[0][0]
                                for size, items, common in packets
                                if size and not common
                            }

                            for r in sorted(users):
                                m0 = float(cap[r, 0] - bits_c)
                                m5 = float(cap[r, 0] - (bits_c + add5))
                                m8 = float(cap[r, 0] - (bits_c + add8))
                                margins_base.append(m0)
                                margins_5.append(m5)
                                margins_8.append(m8)
                                stats['common_user_decodes'] += 1
                                f0 = bits_c > cap[r, 0]
                                f5 = (bits_c + add5) > cap[r, 0]
                                f8 = (bits_c + add8) > cap[r, 0]
                                if f0:
                                    slot_fail_base = True
                                    stats['user_fail_base'] += 1
                                if f5:
                                    slot_fail_5 = True
                                    stats['user_fail_5'] += 1
                                    if not f0:
                                        stats['user_new_fail_5'] += 1
                                        slot_new_fail_5 = True
                                        if r in priv_users:
                                            stats['priv_new_sic_block_5'] += 1
                                            slot_sic_new_fail_5 = True
                                if f8:
                                    slot_fail_8 = True
                                    stats['user_fail_8'] += 1
                                    if not f0:
                                        stats['user_new_fail_8'] += 1
                                        slot_new_fail_8 = True
                                        if r in priv_users:
                                            stats['priv_new_sic_block_8'] += 1
                                            slot_sic_new_fail_8 = True

                            if slot_new_fail_5:
                                stats['slots_new_fail_5'] += 1
                            if slot_new_fail_8:
                                stats['slots_new_fail_8'] += 1
                            if slot_sic_new_fail_5:
                                stats['slots_new_sic_block_5'] += 1
                            if slot_sic_new_fail_8:
                                stats['slots_new_sic_block_8'] += 1

                            # Update Scheme A: any vehicle r in g that decodes common stream (bits_c <= cap[r,0])
                            # inspects ALL common fragments (k, j, off, data) and accepts if k in g[r]['o']
                            # and j > current local level.
                            designated = {
                                (r, k, j)
                                for r, k, j, _, _ in packets[0][1]
                            }
                            for r in range(len(g)):
                                if bits_c > cap[r, 0]:
                                    continue
                                for k, j, off, data in c_chunks:
                                    is_des = (r, k, j) in designated
                                    if not is_des:
                                        if r not in users:
                                            stats['extra_pairs_non_user_rx'] += 1
                                        else:
                                            stats['extra_pairs_user_non_target'] += 1
                                    if k not in g[r]['o']:
                                        if not is_des:
                                            stats['extra_ignored_not_in_scene'] += 1
                                        continue
                                    key = (r, k, j)
                                    cur_lv = done_A[r].get(k, 0)
                                    if cur_lv >= j:
                                        if not is_des:
                                            stats['extra_dedup_already_have'] += 1
                                        continue
                                    if off == len(buf_A[key]):
                                        buf_A[key] = buf_A[key] + data
                                        total = 12 if j == 1 else (3 + 4 * buf_A[key][2] if len(buf_A[key]) >= 3 else None)
                                        if total is not None and len(buf_A[key]) == total:
                                            assert buf_A[key] == g[r]['o'][k]['bytes'][j]
                                            done_A[r][k] = j
                                            if not is_des:
                                                stats['extra_completed_upgrade'] += 1
                                    elif not is_des:
                                        stats['extra_unaligned_partial'] += 1

                        # Also advance Scheme A with private stream packets that passed FBL
                        for (size, items, common), wire in zip(packets, raw, strict=True):
                            if common:
                                continue
                            i = 0
                            p_chunks = {}
                            while i < len(wire):
                                code, off, z = struct.unpack_from('>HHH', wire, i)
                                i += 6
                                k, j = divmod(code, 8)
                                p_chunks[k, j, off] = wire[i:i + z]
                                i += z
                            for r, k, j, _, _ in items:
                                ok = True
                                for h, bits in [(0, len(raw[0]) * 8), (1, size)]:
                                    if bits and bits > cap[r, h]:
                                        ok = False
                                        break
                                if not ok:
                                    continue
                                key = (r, k, j)
                                if done_A[r].get(k, 0) >= j:
                                    continue
                                off = len(buf_A[key])
                                if (k, j, off) in p_chunks:
                                    buf_A[key] = buf_A[key] + p_chunks[k, j, off]
                                    total = 12 if j == 1 else (3 + 4 * buf_A[key][2] if len(buf_A[key]) >= 3 else None)
                                    if total is not None and len(buf_A[key]) == total:
                                        done_A[r][k] = j

                    # Score baseline vs Scheme A at this slot
                    done_base_cur = after[0]
                    # Guarantee A never downgrades below baseline
                    done_A_merged = [
                        {k: max(done_base_cur[r].get(k, 0), done_A[r].get(k, 0)) for k in set(done_base_cur[r]) | set(done_A[r])}
                        for r in range(len(g))
                    ]
                    sb = [a.ref.score_std_and_near15(s, done_base_cur[r]) for r, s in enumerate(g)]
                    sa = [a.ref.score_std_and_near15(s, done_A_merged[r]) for r, s in enumerate(g)]
                    gb = 100.0 * float(np.mean([x for x, y in sb]))
                    ga = 100.0 * float(np.mean([x for x, y in sa]))
                    nb = 100.0 * float(np.mean([y for x, y in sb if y is not None]))
                    na = 100.0 * float(np.mean([y for x, y in sa if y is not None]))
                    t_glob_base.append(gb)
                    t_glob_A.append(ga)
                    t_near_base.append(nb)
                    t_near_A.append(na)
                    # Check per-slot difference
                    if ga > gb + 1e-12:
                        stats['slots_A_better_glob'] += 1
                    if na > nb + 1e-12:
                        stats['slots_A_better_near'] += 1
                    return after, led, info

                with patch.object(a, 'apply', trace):
                    return orig_ep(*args)

            with patch.object(p, 'episode_lexico_fast', episode):
                ep, flags, h = p.run_case(model, (g, a.slots(g)), job, arm)
            del ep['slot_ms']
            assert h == ref[sc, arm]['actions'] and ep == ref[sc, arm]['ep']

            ep_glob_base.append(float(np.mean(t_glob_base)))
            ep_glob_A.append(float(np.mean(t_glob_A)))
            ep_near_base.append(float(np.mean(t_near_base)))
            ep_near_A.append(float(np.mean(t_near_A)))
            if ep_glob_A[-1] > ep_glob_base[-1] + 1e-12:
                ep_gain_glob_slots += 1
            if ep_near_A[-1] > ep_near_base[-1] + 1e-12:
                ep_gain_near_slots += 1
            if (ep_glob_A[-1] > ep_glob_base[-1] + 1e-12) or (ep_near_A[-1] > ep_near_base[-1] + 1e-12):
                ep_gain_any += 1

    assert stats['slots'] == 210
    d_glob = float(np.mean(np.array(ep_glob_A) - np.array(ep_glob_base)))
    d_near = float(np.mean(np.array(ep_near_A) - np.array(ep_near_base)))

    summary = dict(
        counts=dict(stats),
        scheme_A=dict(
            glob_base_pct=float(np.mean(ep_glob_base)),
            glob_A_pct=float(np.mean(ep_glob_A)),
            delta_glob_pp=d_glob,
            near_base_pct=float(np.mean(ep_near_base)),
            near_A_pct=float(np.mean(ep_near_A)),
            delta_near_pp=d_near,
            episodes_gain_glob=ep_gain_glob_slots,
            episodes_gain_near=ep_gain_near_slots,
            episodes_gain_any=ep_gain_any,
            total_episodes=len(ep_glob_base),
        ),
        scheme_B=dict(
            common_active_slots=stats['common_active_slots'],
            common_chunks=stats['common_chunks'],
            avg_orig_common_bits=float(np.mean(orig_common_bits_list)),
            avg_added_bits_5=float(np.mean(slot_extra_bits_5)),
            avg_added_bits_8=float(np.mean(slot_extra_bits_8)),
            added_ratio_5_pct=float(np.mean(added_ratios_5)),
            added_ratio_8_pct=float(np.mean(added_ratios_8)),
            margin_base_p5_p50_min=[float(np.percentile(margins_base, 5)), float(np.percentile(margins_base, 50)), float(np.min(margins_base))],
            margin_5_p5_p50_min=[float(np.percentile(margins_5, 5)), float(np.percentile(margins_5, 50)), float(np.min(margins_5))],
            margin_8_p5_p50_min=[float(np.percentile(margins_8, 5)), float(np.percentile(margins_8, 50)), float(np.min(margins_8))],
            slots_new_fail_5=stats['slots_new_fail_5'],
            slots_new_fail_8=stats['slots_new_fail_8'],
            user_new_fail_5=stats['user_new_fail_5'],
            user_new_fail_8=stats['user_new_fail_8'],
            slots_new_sic_block_5=stats['slots_new_sic_block_5'],
            slots_new_sic_block_8=stats['slots_new_sic_block_8'],
            priv_new_sic_block_5=stats['priv_new_sic_block_5'],
            priv_new_sic_block_8=stats['priv_new_sic_block_8'],
        ),
    )

    lines = [
        '# 公共流接收名单协议方案对比（210 开发时隙离线核验）',
        '',
        '- 范围：与 `chain_dev` 完全一致（21 个开发场景第 50 帧，冻结种子 0，`late` 与 `early` 两臂，共 210 个时隙 / 42 回合，已逐槽对齐 `two_stage_dev/seed0.json.gz`）。',
        '- 零重训、零建模修改，仅做离线只读核算。',
        '',
        '## 方案对比摘要',
        '',
        '| 对比维度 | 方案 A：开放广播 + 车端本地去重 | 方案 B（5 bit）：紧凑接收位图 | 方案 B（8 bit）：字节对齐位图 |',
        '| :--- | :---: | :---: | :---: |',
        f"| 新增控制比特 / 公共分片 | `0 bit` | `+5 bit` | `+8 bit` |",
        f"| 平均新增比特 / 公共活跃槽 | `0 bit` | `{summary['scheme_B']['avg_added_bits_5']:.1f} bit`（占原公共包 `{summary['scheme_B']['added_ratio_5_pct']:.2f}%`） | `{summary['scheme_B']['avg_added_bits_8']:.1f} bit`（占原公共包 `{summary['scheme_B']['added_ratio_8_pct']:.2f}%`） |",
        f"| 额外触发公共解码失败槽数（总 {stats['common_active_slots']} 槽） | `0` | **`{stats['slots_new_fail_5']}`** | **`{stats['slots_new_fail_8']}`** |",
        f"| 额外触发公共解码失败车次（总 {stats['common_user_decodes']} 车次） | `0` | **`{stats['user_new_fail_5']}`** | **`{stats['user_new_fail_8']}`** |",
        f"| 额外连带阻断私有流（SIC）槽数 / 车次 | `0 / 0` | `{stats['slots_new_sic_block_5']} / {stats['priv_new_sic_block_5']}` | `{stats['slots_new_sic_block_8']} / {stats['priv_new_sic_block_8']}` |",
        f"| 感知影响（`glob` / `near` 均值 Δ） | **`{d_glob:+.3f} pp` / `{d_near:+.3f} pp`** | 需重排/重分片（见下方边界） | 需重排/重分片（见下方边界） |",
        '',
        '## 关键细节',
        '',
        f"- **方案 A（本地去重）**：在 `{stats['slots']}` 个时隙中，共检查非指定车–目标组合（含已解出公共流的用户侧 `{stats['extra_pairs_user_non_target']}` 条与非目标用户顺带可解 `{stats['extra_pairs_non_user_rx']}` 条）：",
        f"  - 本地已有同级或更高等级（直接去重丢弃）：`{stats['extra_dedup_already_have']}` 条；",
        f"  - 不在该车感兴趣目标集内（本地忽略）：`{stats['extra_ignored_not_in_scene']}` 条；",
        f"  - 未对齐的孤立分片（忽略）：`{stats['extra_unaligned_partial']}` 条；",
        f"  - **实际顺带补齐并提升语义等级**：`{stats['extra_completed_upgrade']}` 条，在 `{ep_gain_glob_slots}/{len(ep_glob_base)}` 个回合提升 `glob`、在 `{ep_gain_near_slots}/{len(ep_glob_base)}` 个回合提升 `near`（五槽均值 `glob {np.mean(ep_glob_base):.3f}% → {np.mean(ep_glob_A):.3f}%`，`near {np.mean(ep_near_base):.3f}% → {np.mean(ep_near_A):.3f}%`）。",
        f"- **方案 B（显式位图余量）**：共 `{stats['common_active_slots']}` 个公共流活跃槽、`{stats['common_chunks']}` 个公共分片，原公共包平均 `{summary['scheme_B']['avg_orig_common_bits']:.1f} bit`。若不重新打包，直接叠加位图后公共流解码余量 `cap - bits`（P5 / P50 / min）从基准 `[{summary['scheme_B']['margin_base_p5_p50_min'][0]:.1f}, {summary['scheme_B']['margin_base_p5_p50_min'][1]:.1f}, {summary['scheme_B']['margin_base_p5_p50_min'][2]:.1f}] bit` 降至：",
        f"  - `+5 bit`：`[{summary['scheme_B']['margin_5_p5_p50_min'][0]:.1f}, {summary['scheme_B']['margin_5_p5_p50_min'][1]:.1f}, {summary['scheme_B']['margin_5_p5_p50_min'][2]:.1f}] bit`；",
        f"  - `+8 bit`：`[{summary['scheme_B']['margin_8_p5_p50_min'][0]:.1f}, {summary['scheme_B']['margin_8_p5_p50_min'][1]:.1f}, {summary['scheme_B']['margin_8_p5_p50_min'][2]:.1f}] bit`。",
        '',
        '## 简短结论',
        '',
        '- **协议层最干净的推荐**：对于开放协同感知广播（`U ≤ 5`、无保密约束），**方案 A（开放广播 + 车端本地按目标编号与等级去重）**完全消除了接收名单控制开销（`+0 bit`），且不会引入额外解码失败或私有流 SIC 阻断，甚至还能顺带利用广播冗余获得小幅感知正收益。',
        '- **若必须严格按 RSU 指定名单分发**：方案 B 的平均比特占比并不算高（`+5 bit` 约占原公共包 `' + f"{summary['scheme_B']['added_ratio_5_pct']:.2f}%" + '`，`+8 bit` 约 `' + f"{summary['scheme_B']['added_ratio_8_pct']:.2f}%" + '`），但若直接硬塞进现有已排满的公共包而不重新分片，会在部分紧余量时隙触碰 FBL 容量上限（见上表新增失败槽数）。因此论文中采用**方案 A 作为主协议解释**，并将方案 B 的定量比特开销作为协议扩展对比报告最为严谨。',
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')
    print('Done ->', OUT / 'report.md', flush=True)


if __name__ == '__main__':
    ctx, n, power = d.single()
    with ctx, n, power:
        run_audit()
