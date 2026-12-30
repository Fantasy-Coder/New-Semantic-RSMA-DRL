"""Phase 2: PPO Training Data Diversity Experiment (35 vs 140 vs 350 snapshots).

Strictly isolated single-variable experiment vs ppo_scale1 (1x = 24 epochs = 576 eps):
  - Fixed BC init weights (bc_0, bc_1, bc_2)
  - Fixed network architecture, K5r inference flow, reward function, optimizer, lr=1e-4,
    batch=24 episodes/epoch, epochs=24 (576 total episodes per seed — exact same interaction budget)
  - ONLY variable: training snapshot pool size within the exact same 7 TRAIN scenes:
      * 35  snapshots (ppo_scale1/{seed}_24.pt, verified frozen baseline)
      * 140 snapshots (FRAMES_140 subset of tmp_scale2_350)
      * 350 snapshots (full tmp_scale2_350)
  - Same-round, same-hardware interleaved evaluation on all 105 dev snapshots (21 scenes x 5 frames)
    measuring BOTH decision quality and online CPU latency (P50 / P95 ms).
  - Zero edits to frozen main, explore/urllc-qos, physical layer, or holdout37.

Run: python -B -m downlink.ppo_scale2
"""
import collections
import json
import pickle
import time
import numpy as np
import torch
from scipy.stats import t as student

from . import dev6 as dv
from .alpha_fair import episode
from .ppo_scale1 import OUT as S1_OUT, local
from .ppo_scale2_data import FRAMES_140, FRAMES_350, OUT_CACHE, TRAIN
from .paired_ppo import a, load, reference, trajectory, MT

OUT = a.OUT / 'ppo_scale2'


def train_pool(gs, seed, tag, epochs=24):
    """Exact same training loop as ppo_scale1.train, capped at 24 epochs (576 eps)."""
    ckpt_path = OUT / f'{tag}_s{seed}.pt'
    hist_path = OUT / f'{tag}_s{seed}.json'
    if ckpt_path.exists():
        print(f'[skip existing] {ckpt_path.name}', flush=True)
        return
    net = load('bc', seed).train()
    torch.manual_seed(seed)
    opt = torch.optim.Adam([p for k, p in net.named_parameters() if not k.startswith('critic.')], lr=1e-4)
    tabs = [reference(g) for g in gs]
    rng = np.random.default_rng(945)
    hist = []
    t0 = time.time()
    for epoch in range(epochs):
        buf = []
        scores = []
        for i in rng.permutation(len(gs))[:24]:
            g = gs[i]
            slots = list(a.ref.make_block_fading_slots(g, g[0]['sc'], g[0]['fr'] + (epoch + 10) * 1000, True, 4., .02)[2])
            _, base = trajectory(net, g, tabs[i], slots, True)
            samples, ret, ref = local(net, g, tabs[i], slots, epoch == 0)
            assert base[0] == ref[0]
            scores.append([ret[0], base[0]])
            buf.extend((x, j, z, l, ret[t] - ref[t]) for x, j, z, l, t in samples)
        x, j, z, l, y = zip(*buf)
        X, J, Z, L = torch.stack(x), torch.cat(j), torch.cat(z), torch.cat(l)
        adv = torch.tensor(y, dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for step in range(4):
            _, _, lp, _ = net(X, J, Z)
            if not step:
                assert torch.allclose(lp, L, atol=1e-5)
            ratio = (lp - L).exp()
            loss = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
            loss = loss - .01 * net.hm - .005 * net.hg - .001 * net.hz
            net.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        hist.append([epoch, (np.mean(scores, 0) * 2).tolist(), torch.bincount(MT[J].long(), minlength=3).tolist()])
        if (epoch + 1) in (12, 24):
            print(f'{tag} seed={seed} ep={epoch+1:2d}/{epochs} ({time.time()-t0:4.1f}s) {hist[-1]}', flush=True)
    torch.save(net.state_dict(), ckpt_path)
    hist_path.write_text(json.dumps(hist), encoding='utf-8')


def summarize_rows(rows):
    # row fields: [sc, fr, seed, refine, t, u100, g100, n100, ms, chg, sentC, sentP, effC, effP, rxC, rxP, veh]
    arr = np.asarray(rows, dtype=np.float64)
    u = float(arr[:, 5].mean())
    giou = float(arr[:, 6].mean())
    niou = float(arr[:, 7].mean())
    active_ms = arr[arr[:, 8] > 0, 8]
    p50 = float(np.percentile(active_ms, 50)) if len(active_ms) else 0.0
    p95 = float(np.percentile(active_ms, 95)) if len(active_ms) else 0.0
    act_slots = int((arr[:, 8] > 0).sum())
    dtx = int(((arr[:, 10] > 0) & (arr[:, 11] > 0)).sum())
    drx = int(((arr[:, 14] > 0) & (arr[:, 15] > 0)).sum())
    eff_c = float(arr[:, 12].sum())
    eff_p = float(arr[:, 13].sum())
    peff = 100.0 * eff_p / max(eff_c + eff_p, 1.0)
    return dict(
        u=u, giou=giou, niou=niou,
        active_slots=act_slots,
        dual_tx_pct=100.0 * dtx / max(act_slots, 1),
        dual_rx_pct=100.0 * drx / max(act_slots, 1),
        peff_pct=peff,
        p50_ms=p50, p95_ms=p95,
    )


def paired_21(rows_x, rows_y, scenes):
    def sc_mean(rs):
        return np.array([np.mean([r[5] for r in rs if r[0] == sc]) for sc in scenes], dtype=np.float64)
    d = sc_mean(rows_x) - sc_mean(rows_y)
    m = float(d.mean())
    h = float(student.ppf(0.975, len(scenes) - 1) * d.std(ddof=1) / np.sqrt(len(scenes)))
    return dict(mean=m, ci95=[m - h, m + h], wtl=[int((d > 1e-9).sum()), int((np.abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())])


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. Load 350-snapshot training pool and split strictly into 140 and 350
    all_350 = pickle.loads(OUT_CACHE.read_bytes())
    assert len(all_350) == 350 and set(g[0]['sc'] for g in all_350) == set(TRAIN)
    pool_140 = [g for g in all_350 if g[0]['fr'] in set(FRAMES_140)]
    assert len(pool_140) == 140 and set(g[0]['sc'] for g in pool_140) == set(TRAIN)
    print(f'Loaded training pools: 140={len(pool_140)}, 350={len(all_350)} (all from TRAIN={TRAIN})', flush=True)

    # 2. Train 140 and 350 (seeds 0, 1, 2) with exact same 576-ep budget as ppo_scale1 (35)
    for tag, gs in (('d140', pool_140), ('d350', all_350)):
        for seed in (0, 1, 2):
            train_pool(gs, seed, tag, epochs=24)

    # 3. Same-round, same-hardware interleaved evaluation on all 105 dev snapshots
    model, dev_gs = dv.dev()
    dev_scenes = sorted({g[0]['sc'] for g in dev_gs})
    assert len(dev_scenes) == 21 and len(dev_gs) == 105

    bc_paths = {i: p for k, i, p in dv.paths() if k == 'bc' and i < 3}
    jobs = []
    for i in (0, 1, 2):
        jobs.append(('bc', i, dv.network(bc_paths[i])))
        jobs.append(('d35', i, dv.network(S1_OUT / f'{i}_24.pt')))
        jobs.append(('d140', i, dv.network(OUT / f'd140_s{i}.pt')))
        jobs.append(('d350', i, dv.network(OUT / f'd350_s{i}.pt')))

    rows = collections.defaultdict(list)
    rng = np.random.default_rng(2026)
    warm = set()
    t_eval = time.time()
    for n, ix in enumerate(rng.permutation(len(dev_gs))):
        g = dev_gs[ix]
        slots = a.slots(g)
        if len(g) not in warm:
            for tag, seed, net in jobs:
                episode(g, slots, model, 'pair_v2', net, seed, 5, 1)
            warm.add(len(g))
        for j in rng.permutation(len(jobs)):
            tag, seed, net = jobs[j]
            kind = 'bc' if tag == 'bc' else 'pair_v2'
            batch = episode(g, slots, model, kind, net, seed, 5, 1)
            rows[tag].extend(batch)
        if (n + 1) % 35 == 0 or (n + 1) == len(dev_gs):
            print(f'evaluated {n+1}/{len(dev_gs)} dev snapshots ({time.time()-t_eval:.1f}s)', flush=True)

    summary = {}
    per_seed = {}
    print('\n=== Phase 2: Data Diversity Summary (105 dev snapshots, 3 seeds, K5r, same round) ===', flush=True)
    for tag in ('bc', 'd35', 'd140', 'd350'):
        s = summarize_rows(rows[tag])
        summary[tag] = s
        per_seed[tag] = [summarize_rows([r for r in rows[tag] if r[2] == i]) for i in (0, 1, 2)]
        print(
            f"{tag:4s} | U={s['u']:.4f} | gIoU={s['giou']:.3f}% nIoU={s['niou']:.3f}% "
            f"| dTX={s['dual_tx_pct']:.2f}% dRX={s['dual_rx_pct']:.2f}% pEff={s['peff_pct']:.2f}% "
            f"| P50={s['p50_ms']:.2f}ms P95={s['p95_ms']:.2f}ms",
            flush=True,
        )
        print('  seeds U:', [round(x['u'], 4) for x in per_seed[tag]], 'pEff:', [round(x['peff_pct'], 2) for x in per_seed[tag]], flush=True)

    pairs = {}
    for x, y in [('d35', 'bc'), ('d140', 'bc'), ('d350', 'bc'), ('d140', 'd35'), ('d350', 'd35'), ('d350', 'd140')]:
        p = paired_21(rows[x], rows[y], dev_scenes)
        pairs[f'{x}-{y}'] = p
        print(f"  {x:4s} - {y:4s}: {p['mean']:+.5f}  CI95=[{p['ci95'][0]:+.5f}, {p['ci95'][1]:+.5f}]  W/T/L={p['wtl']}", flush=True)

    dv.save(OUT / 'summary.json', dict(summary=summary, per_seed=per_seed, pairs=pairs))
    dv.save(OUT / 'rows.json', rows)

    lines = [
        '# 第二阶段：PPO 训练数据多样性验证（35 vs 140 vs 350 快照）',
        '',
        '固定 7 个训练场景、3 个 BC 初始化权重、网络结构、`K5r` 推理流程、奖励函数与总交互预算（24 epochs × 24 = 576 回合/种子），仅扩大训练快照数量。',
        '同轮同硬件交错评估于 21 个开发场景、105 个快照（未触碰 37 个留出场景）。',
        '',
        '| 实验组 | 驾驶效用 U | 全局 IoU | 近场 IoU | 真实双发 | 真实双收 | 私有有效占比 | P50 (ms) | P95 (ms) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    labels = {'bc': '纯 BC', 'd35': 'PPO-35 (1×)', 'd140': 'PPO-140', 'd350': 'PPO-350'}
    for tag in ('bc', 'd35', 'd140', 'd350'):
        s = summary[tag]
        lines.append(
            f"| {labels[tag]} | {s['u']:.4f} | {s['giou']:.3f}% | {s['niou']:.3f}% | "
            f"{s['dual_tx_pct']:.2f}% | {s['dual_rx_pct']:.2f}% | {s['peff_pct']:.2f}% | "
            f"{s['p50_ms']:.2f} | {s['p95_ms']:.2f} |"
        )
    lines.extend(['', '## 配对统计检验（21 场景）', '', '| 对比 | ΔU | 95% CI | W/T/L |', '| :--- | :---: | :---: | :---: |'])
    for key, p in pairs.items():
        lines.append(f"| {key} | {p['mean']:+.5f} | [{p['ci95'][0]:+.5f}, {p['ci95'][1]:+.5f}] | {p['wtl']} |")
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Saved {OUT / "summary.json"} and {OUT / "report.md"}', flush=True)


if __name__ == '__main__':
    l, n, p = dv.single()
    with l, n, p:
        run()
