"""Single-seed FBL-aware BC+PPO fine-tuning probe (dev-only comparison vs frozen pair_v2 seed 0).

Strictly isolated:
  - Does NOT modify any frozen files, weights, tags, or holdout37 results.
  - Starts from frozen bc0.pt (seed 0) and runs the exact bc_hppo.py PPO schedule
    (4 critic-warmup epochs + 24 PPO epochs, same 35 training groups) with FBL
    short-packet rate checking and candidate capping active inside episode rollouts.
  - Evaluates both frozen pair_v2 (seed 0) and FBL-fine-tuned policy (seed 0) on the
    21 dev scenes x 5 frames = 105 snaps under urllc_joint_dev6.replay(..., arm='FF').
  - Saves outputs strictly to downlink/audit/fbl_retrain_probe/.

Run: python -u -B -m downlink.fbl_retrain_probe
"""
import json
import math
import time
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import t as student_t
from torch.nn import functional as F

from . import bc_hppo as bh, dev6 as d, fbl_reval_dev as f, hppo_gae as h, urllc_joint_dev6 as u6
from .deadline3_report import measure
from .hppo_gae import MT, Policy, reference

a = d.a
OUT = a.OUT / 'fbl_retrain_probe'


def paired_ci(sc_x, sc_y, expected_n=21):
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


def train_fbl_ppo(seed=0):
    gs = bh.groups()
    tabs = list(map(reference, gs))
    torch.manual_seed(seed)
    net = Policy()
    bc_path = bh.OUT / f'bc{seed}.pt'
    bc_state = torch.load(bc_path, map_location='cpu', weights_only=True)
    net.load_state_dict(bc_state)

    orig_select = a.select
    orig_apply = a.apply

    def fbl_select(g, state, pol, cs):
        return orig_select(g, state, pol, f.fbl_cap_cands(cs, len(g)))

    def fbl_apply(st, ledger, act, pol, w, G, t):
        if act is None:
            return st, ledger, {}
        packets = act[1]
        c = packets[0][0]
        users = {item[0] for _, items, _ in packets for item in items}
        private = {items[0][0]: size for size, items, common in packets if size and not common}
        n = int(c > 0) * len(users) + len(private)
        shannon_rate = a.ar.rates(G[None], w[None], a.RES)[0, 0]
        rate = f.fbl_transform(shannon_rate, n)
        return a.ref.step_rsma_ledger(st, packets, rate, ledger, t)

    rng = np.random.default_rng(945)
    warm = torch.optim.Adam(net.critic.parameters(), lr=0.003)
    opt = torch.optim.Adam([
        dict(params=[p for k, p in net.named_parameters() if not k.startswith('critic.')], lr=0.0001),
        dict(params=net.critic.parameters(), lr=0.003),
    ])

    t0 = time.perf_counter()
    hist = []
    with patch.object(a, 'select', fbl_select), patch.object(a, 'apply', fbl_apply):
        for epoch in range(-4, 24):
            buf, scores = [], []
            order = rng if epoch >= 0 else np.random.default_rng(400 + epoch)
            for i in order.permutation(len(gs))[:24]:
                rows, y = h.episode(net, gs[i], tabs[i], epoch + 10)
                buf.extend(rows)
                scores.append(y)
            x, j, z, l, y = zip(*buf)
            X, J, Z, L = torch.stack(x), torch.cat(j), torch.cat(z), torch.cat(l)
            Y = torch.tensor(y, dtype=torch.float32)
            with torch.no_grad():
                _, _, lp, val = net(X, J, Z)
                assert torch.allclose(lp, L, atol=1e-5)
                adv = Y - val
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            for _ in range(4):
                _, _, lp, val = net(X, J, Z)
                loss = 0.5 * F.mse_loss(val, Y)
                if epoch >= 0:
                    ratio = (lp - L).exp()
                    loss = loss - torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    loss = loss - 0.01 * net.hm - 0.005 * net.hg - 0.001 * net.hz
                net.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                (warm if epoch < 0 else opt).step()
            hist.append([epoch, float(np.mean(scores)), torch.bincount(MT[J].long(), minlength=3).tolist()])
            if epoch in (-1, 0, 7, 15, 23):
                print(f'train ep={epoch:2d} score={hist[-1][1]:.4f} modes={hist[-1][2]}', flush=True)

    train_s = time.perf_counter() - t0
    torch.save(net.state_dict(), OUT / f'fbl_ft_s{seed}.pt')
    (OUT / f'train_s{seed}.json').write_text(json.dumps(dict(train_s=train_s, hist=hist), indent=2), encoding='utf8')
    print(f'Saved fbl_ft_s{seed}.pt ({train_s:.1f}s)', flush=True)
    return net.eval(), train_s


def evaluate_dev_ff(frozen_net, fbl_net, seed=0):
    model, groups = d.dev()
    assert len(groups) == 105
    for g in groups:
        a.encode(model, g)
    cases = [(g, a.slots(g)) for g in groups]

    jobs = [
        ('frozen_K5r', 'pair_v2', frozen_net, seed, 5, 1),
        ('fbl_ft_K5r', 'pair_v2', fbl_net, seed, 5, 1),
    ]
    # Warmup
    for job in jobs:
        u6.replay(model, *cases[0], job, 'FF')

    tasks = [(i, j) for i in range(len(cases)) for j in range(len(jobs))]
    rng = np.random.default_rng(202632)
    data = {}
    for rep in range(3):
        for ix in rng.permutation(len(tasks)):
            i, j = tasks[ix]
            ep = u6.replay(model, *cases[i], jobs[j], 'FF')
            ms = ep.pop('slot_ms')
            if rep == 0:
                data[ix] = (ep, [])
            else:
                assert data[ix][0] == ep
            data[ix][1].append(ms)
        print(f'eval round {rep} ({len(tasks)} episodes)', flush=True)

    by_m = {}
    for e, ms in data.values():
        by_m.setdefault(e['method'], []).append((e, ms))

    summary = {}
    sc_u, sc_ad, sc_s10 = {}, {}, {}
    lines = [
        '# FBL 感知单种子重训小试（21 开发场景 × 5 帧 = 105 快照，种子 0，FF 口径）',
        '',
        '- 训练：从冻结 `bc0.pt` 出发，复用 `bc_hppo.py` 相同超参（4 轮 critic 预热 + 24 轮 PPO），仅在回合交互中接入 `fbl_cap_cands` 与 `fbl_transform`（`n=144`、`ε=1e-5`）。',
        '- 对比：冻结香农训练 `pair_v2_K5r`（种子 0）vs FBL 微调 `fbl_ft_K5r`（种子 0），两者均启用 `lexico_s5` 与 `FF` 短包前置，三轮交错计时。',
        '- 本探针仅作开发集验证，不替换任何冻结权重。',
        '',
        '| 模型 | 成功 / 总数 | 违约 % | 全收 % | 五槽 100J | 公/私通过 % | 双发/双收槽 | 私有有效 % | 期望残余误块 (C/P) | 活跃 P50/P95 ms | 10 ms 串行按时 % (范围) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]

    for method in ['frozen_K5r', 'fbl_ft_K5r']:
        es = by_m[method]
        runs = [[dict(e, slot_ms=ms[r]) for e, ms in es] for r in range(3)]
        v = measure(runs[0], 5, 0)
        slots = [r for e in runs[0] for r in e['slot_rx']]
        n_act = sum(t > 0 for e in runs[0] for t in e['slot_ms'])
        rx = sum(r[4] > 0 and r[5] > 0 for r in slots)
        tot_eff = sum(r[2] + r[3] for r in slots)
        peff_pct = 100.0 * sum(r[3] for r in slots) / tot_eff if tot_eff else 0.0
        ck = np.sum([e['checks'] for e, ms in es], axis=(0, 1))
        cp = '/'.join(f'{100.0 * x / y:.2f}' if y else '—' for x, y in zip(ck[::2], ck[1::2]))
        bl = np.array([row for e, ms in es for row in e['bler']], dtype=float)
        timing = np.percentile([x for e, ms in es for m in ms for x in m if x > 0], [50, 95]).tolist()
        s10 = [measure(run, 10, 1)['crit_deliv_pct'] for run in runs]

        su, sad, ss10 = {}, {}, {}
        for e, ms in es:
            sc = e['sc']
            su.setdefault(sc, []).append(float(np.mean(e['u_by_t'])))
            done = [1.0 if r['first_done_t'] is not None else 0.0 for r in e['req_events']]
            if done:
                sad.setdefault(sc, []).extend(done)
            for r_idx in range(3):
                t_acc = 0.0
                slot_t = []
                for dt_cpu in ms[r_idx]:
                    t_acc += dt_cpu + 1.0
                    slot_t.append(t_acc)
                for ev_rec in e['req_events']:
                    ft = ev_rec['first_done_t']
                    ss10.setdefault(sc, []).append(1.0 if (ft is not None and slot_t[ft] <= 10.0) else 0.0)
        sc_u[method] = {k: float(np.mean(vs)) for k, vs in su.items()}
        sc_ad[method] = {k: 100.0 * float(np.mean(vs)) for k, vs in sad.items()}
        sc_s10[method] = {k: 100.0 * float(np.mean(vs)) for k, vs in ss10.items()}

        summary[method] = dict(
            air=v,
            dual_rx_slots=rx,
            peff_pct=peff_pct,
            checks=ck.tolist(),
            sum_bler=[float(bl[:, 1].sum()), float(bl[:, 4].sum())],
            max_bler=[float(bl[:, 2].max()), float(bl[:, 5].max())],
            cpu_p50_p95=timing,
            serial_10ms=s10,
        )
        lines.append(
            f"| {method} | {v['delivered']}/{v['tot_req']} | {v['p_vio_pct']:.2f} | "
            f"{v['per_car_all_crit_pct']:.2f} | {v['u5']:.4f} | {cp} | "
            f"{v['dual_tx']}/{rx} | {peff_pct:.2f} | {bl[:,1].sum():.2e}/{bl[:,4].sum():.2e} | "
            f"{timing[0]:.2f}/{timing[1]:.2f} | {np.mean(s10):.2f} ({min(s10):.2f}–{max(s10):.2f}) |"
        )

    du = paired_ci(sc_u['fbl_ft_K5r'], sc_u['frozen_K5r'], 21)
    da = paired_ci(sc_ad['fbl_ft_K5r'], sc_ad['frozen_K5r'], 21)
    ds = paired_ci(sc_s10['fbl_ft_K5r'], sc_s10['frozen_K5r'], 21)
    summary['paired_21scene_fbl_minus_frozen'] = dict(u5=du, air_deliv_pp=da, s10_deliv_pp=ds)

    lines += [
        '',
        '## 21 场景配对差值（`fbl_ft_K5r - frozen_K5r`）',
        '',
        '| 指标 | 均值 Δ [95% CI] | W/T/L |',
        '| :--- | :---: | :---: |',
        f"| 五槽 100J | {du['mean']:+.4f} [{du['lo']:+.4f}, {du['hi']:+.4f}] | {du['wtl']} |",
        f"| 空口交付率 pp | {da['mean']:+.2f} [{da['lo']:+.2f}, {da['hi']:+.2f}] | {da['wtl']} |",
        f"| 10 ms 串行交付率 pp | {ds['mean']:+.2f} [{ds['lo']:+.2f}, {ds['hi']:+.2f}] | {ds['wtl']} |",
    ]
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')
    print('Done ->', OUT / 'report.md', flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert a.ar.phy.PT == a.PT and a.ar.N == a.NOISE and a.RES == 1e-4
    w_path = {i: p for kind, i, p in d.paths() if kind == 'pair_v2'}[0]
    frozen_net = d.network(w_path)
    fbl_net, _ = train_fbl_ppo(seed=0)
    evaluate_dev_ff(frozen_net, fbl_net, seed=0)


if __name__ == '__main__':
    l, n, p = d.single()
    with l, n, p:
        main()
