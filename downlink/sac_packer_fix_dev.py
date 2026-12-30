"""Zero-retrain evaluation of the 2 packing-consistency bug fixes in the repairer.

ONLY change vs sac_idle_fix_dev.execute_repaired(..., 'mask_and_renorm'):
  When reason == 'pack_conflict_priv_empty' and all private users pass cap > HEADER:
    1. Use the real common packer: act_c = a.select(g, st, 'C', [('C', [], cap, 0)])
       to obtain exact packed items used[(u, k)] = (j, take) (includes target dedup).
    2. Enforce exact remaining-fragment rule: an item (u, k, j, left) remains eligible
       iff (u, k) not in used OR (used[(u, k)][0] == j and used[(u, k)][1] < left).
       (Previously, common sending a box falsely allowed private to send a hull.)

Does NOT add arm-C online value comparison, does NOT add extra fallback beyond the
existing `elif mode == 'M' and reason != 'common_cap_low'` branch, does NOT retrain,
and does NOT touch holdout37 or frozen branches.

Run: python -B -m downlink.sac_packer_fix_dev
"""
from collections import Counter
from time import perf_counter_ns as clock
import numpy as np
import torch
from scipy.stats import t as student

from . import sac_masked_nextstate_p0 as p0
from . import sac_masked_perm_p02 as p2
from . import sac_masked_critic_p1 as p1
from .dev6 import a, digest, read, save, single
from .driving_objective import reference, utility
from .sac_aligned_eval import summarize
from .sac_idle_fix_dev import (
    HEADER,
    action_to_power_masked,
    classify_unsent,
    eval_common_cand,
    eval_pm_cand,
    execute_repaired,
)

D = a.OUT / 'sac_packer_fix_dev'


def execute_repaired_exact(g, st, h, var, S, act_np, kind='v2'):
    n_users = len(g)
    orders = a.ref.build_orders_v2(g, *st, (1, 2), 'nofb_rel')
    valid_mask = [bool(orders[u + 1]) for u in range(n_users)]
    p, ids, mode = action_to_power_masked(act_np, n_users, kind, valid_mask)
    c, w = eval_common_cand(h, var, S) if not ids else eval_pm_cand(h, var, S, p, ids, mode)
    act = a.select(g, st, 'CPM', [c])
    if act is not None:
        return act, w, c, False, None

    reason = classify_unsent(g, st, c)
    if mode in ('P', 'M') and ids:
        cap = c[2]
        keep = [u for u in ids if int(float(cap[u, 1])) // 8 * 8 > HEADER]
        if reason == 'pack_conflict_priv_empty' and len(keep) == len(ids):
            # Fix 1: use the real common packer (exact target dedup)
            act_c = a.select(g, st, 'C', [('C', [], cap, 0)])
            used = {(u, k): (j, take) for u, k, j, take, _ in act_c[1][0][1]} if act_c else {}
            # Fix 2: exact same-representation remaining-fragment rule
            new_keep = []
            for u in ids:
                has_left = any(
                    ((u, k) not in used) or (used[(u, k)][0] == j and used[(u, k)][1] < left)
                    for (k, j, left), _ in orders[u + 1]
                )
                if has_left:
                    new_keep.append(u)
            keep = new_keep

        if keep:
            p2_vec = np.zeros(n_users + 1, dtype=np.float64)
            if mode == 'M' and reason != 'common_cap_low':
                p2_vec[0] = p[0]
                sub = np.array([p[u + 1] for u in keep], dtype=np.float64)
                p2_vec[[u + 1 for u in keep]] = (1.0 - p[0]) * (sub / max(sub.sum(), 1e-12))
                m2 = 'M'
            else:
                sub = np.array([p[u + 1] for u in keep], dtype=np.float64)
                p2_vec[[u + 1 for u in keep]] = sub / max(sub.sum(), 1e-12)
                m2 = 'P'
            c2, w2 = eval_pm_cand(h, var, S, p2_vec, keep, m2)
            act2 = a.select(g, st, 'CPM', [c2])
            if act2 is not None:
                return act2, w2, c2, True, f'{mode}->{m2}'
        elif mode == 'M' and reason != 'common_cap_low':
            c2, w2 = eval_common_cand(h, var, S)
            act2 = a.select(g, st, 'CPM', [c2])
            if act2 is not None:
                return act2, w2, c2, True, f'{mode}->C'
    return act, w, c, False, f'unsent({reason})'


@torch.inference_mode()
def eval_episode(g, model, job, fixed):
    key, seed, net, obs = job
    st = a.empty(g)
    led = {}
    rows = []
    slot_info = []
    tab = None
    for t, (H, G, post) in enumerate(a.slots(g)):
        start = clock()
        if not t:
            a.encode(model, g)
        active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        act = w = None
        rep_tag = None
        mode_tag = 'inactive'
        if active:
            x = obs(g, st, H, t)
            z = net.sample(*(torch.from_numpy(v)[None] for v in p1.encode_obs_np(x, len(g))), greedy=True)[0][0].numpy()
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            if fixed:
                act, w, c, repaired, rep_tag = execute_repaired_exact(g, st, h, var, S, z, 'v2')
                mode_tag = c[0] if act else 'EMPTY'
            else:
                act, w, c = execute_repaired(g, st, h, var, S, z, 'v2', 'mask_and_renorm')
                mode_tag = c[0] if act else 'EMPTY'
                if not act:
                    rep_tag = f'unsent({classify_unsent(g, st, c)})'
        a.wire(g, act)
        ms = (clock() - start) / 1e6
        if tab is None:
            tab = reference(g)
        st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
        u = 100.0 * utility(tab, st[0])
        scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
        rows.append([
            g[0]['sc'], 50, seed, 0, t, u,
            100.0 * np.mean([i for i, j in scores]),
            100.0 * np.mean([j for i, j in scores if j is not None]),
            ms if active else 0.0, 0,
            *[r.get(k, 0) for k in ('sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p')],
            len(g),
        ])
        slot_info.append(dict(sc=g[0]['sc'], seed=seed, t=t, active=active, mode=mode_tag, rep=rep_tag, u=u))
    return rows, slot_info


def run():
    D.mkdir(parents=True, exist_ok=True)
    _, gs, m = p1.inputs()
    jobs = []
    hashes = {}
    old = {}
    for k, mod, obs in [('p0', p0, p0.obs_fn), ('p02', p2, p2.obs_perm_invariant), ('p1', p1, p2.obs_perm_invariant)]:
        old[k] = read(mod.OUT / 'rows.json')
        for i in range(3):
            file = mod.OUT / f'sac_{k}_{i}.pt'
            hashes[file.name] = digest(file)
            net = p1.Actor()
            net.load_state_dict(torch.load(file, weights_only=True))
            jobs.append((k, i, net.eval(), obs))

    ref = read(p1.ALIGNED_OUT / 'rows.json')['Common']

    def sort_rows(rs):
        return sorted(rs, key=lambda r: (r[0], r[2], r[4]))

    def scene_means(rs):
        return np.array([np.mean([r[5] for r in rs if r[0] == g[0]['sc']]) for g in gs])

    def paired_diff(x, y):
        d = scene_means(x) - scene_means(y)
        v = float(d.mean())
        h = float(student.ppf(0.975, 20) * d.std(ddof=1) / np.sqrt(21))
        return [v, v - h, v + h, int(sum(d > 1e-9)), int(sum(d < -1e-9))]

    rows = {f'{k}_{arm}': [] for k in old for arm in ('orig', 'fixed')}
    infos = {f'{k}_{arm}': [] for k in old for arm in ('orig', 'fixed')}

    for job in jobs:
        k = job[0]
        for g in gs:
            r_o, i_o = eval_episode(g, m, job, fixed=False)
            r_f, i_f = eval_episode(g, m, job, fixed=True)
            rows[f'{k}_orig'].extend(r_o)
            infos[f'{k}_orig'].extend(i_o)
            rows[f'{k}_fixed'].extend(r_f)
            infos[f'{k}_fixed'].extend(i_f)

    stats = {}
    changed_slots = {}
    for k in old:
        # Strict reproduction check against stored rows.json (945 total across p0/p02/p1)
        np.testing.assert_allclose(
            np.delete(sort_rows(old[k]), 8, 1),
            np.delete(sort_rows(rows[f'{k}_orig']), 8, 1),
            rtol=0, atol=1e-9,
        )
        for arm in ('orig', 'fixed'):
            name = f'{k}_{arm}'
            rs = rows[name]
            inf = infos[name]
            s = summarize(rs)
            s['active_slots'] = int(sum(1 for x in inf if x['active']))
            s['unsent'] = int(sum(1 for x in inf if x['mode'] == 'EMPTY'))
            s['rep_counts'] = dict(Counter(x['rep'] for x in inf if x['rep'] is not None))
            s['modes'] = dict(Counter(x['mode'] for x in inf if x['active']))
            s['vs_common'] = paired_diff(rs, ref)
            s['seeds'] = []
            for i in range(3):
                rs_i = [r for r in rs if r[2] == i]
                inf_i = [x for x in inf if x['seed'] == i]
                si = summarize(rs_i)
                si['active_slots'] = int(sum(1 for x in inf_i if x['active']))
                si['unsent'] = int(sum(1 for x in inf_i if x['mode'] == 'EMPTY'))
                si['modes'] = dict(Counter(x['mode'] for x in inf_i if x['active']))
                s['seeds'].append(si)
            stats[name] = s
        stats[f'{k}_fixed_minus_orig'] = paired_diff(rows[f'{k}_fixed'], rows[f'{k}_orig'])
        diffs = []
        for a_i, b_i in zip(infos[f'{k}_orig'], infos[f'{k}_fixed']):
            if a_i['mode'] != b_i['mode'] or abs(a_i['u'] - b_i['u']) > 1e-9:
                diffs.append(dict(
                    sc=a_i['sc'], seed=a_i['seed'], t=a_i['t'],
                    orig_mode=a_i['mode'], orig_rep=a_i['rep'], orig_u=round(a_i['u'], 4),
                    fixed_mode=b_i['mode'], fixed_rep=b_i['rep'], fixed_u=round(b_i['u'], 4),
                    du=round(b_i['u'] - a_i['u'], 4),
                ))
        changed_slots[k] = diffs

        so, sf = stats[f'{k}_orig'], stats[f'{k}_fixed']
        print(f'\n=== {k.upper()} ===', flush=True)
        print(
            f"  orig : U={so['mean'][0]:.4f} gIoU={so['mean'][1]:.3f}% nIoU={so['mean'][2]:.3f}% "
            f"idle={so['unsent']}/{so['active_slots']} dTX={100*so['dual']/so['active_slots']:.1f}% "
            f"dRX={100*so['rx']/so['active_slots']:.1f}% pEff={so['private']:.2f}%",
            flush=True,
        )
        print(
            f"  fixed: U={sf['mean'][0]:.4f} gIoU={sf['mean'][1]:.3f}% nIoU={sf['mean'][2]:.3f}% "
            f"idle={sf['unsent']}/{sf['active_slots']} dTX={100*sf['dual']/sf['active_slots']:.1f}% "
            f"dRX={100*sf['rx']/sf['active_slots']:.1f}% pEff={sf['private']:.2f}%",
            flush=True,
        )
        df = stats[f'{k}_fixed_minus_orig']
        print(f"  fixed - orig  : {df[0]:+.4f} CI95=[{df[1]:+.4f}, {df[2]:+.4f}] W/T/L={df[3:]}")
        vc = sf['vs_common']
        print(f"  fixed - Common: {vc[0]:+.4f} CI95=[{vc[1]:+.4f}, {vc[2]:+.4f}] W/T/L={vc[3:]}")
        print(f"  changed slots : {len(diffs)}")
        for d in diffs:
            print(f"    sc={d['sc']:2d} s={d['seed']} t={d['t']} | {d['orig_mode']}({d['orig_rep']}) {d['orig_u']:.4f} -> {d['fixed_mode']}({d['fixed_rep']}) {d['fixed_u']:.4f} (du={d['du']:+.4f})")
        for i, si in enumerate(sf['seeds']):
            print(f"    seed {i}: U={si['mean'][0]:.4f} idle={si['unsent']}/{si['active_slots']} dTX={100*si['dual']/si['active_slots']:.1f}% dRX={100*si['rx']/si['active_slots']:.1f}% pEff={si['private']:.2f}%")

    save(D / 'result.json', dict(stats=stats, changed_slots=changed_slots, hashes=hashes))

    lines = [
        '# 装包一致性两处逻辑错误修复（零重训复评）',
        '',
        '固定 9 份权重（`P0-1 / P0-2 / P1` 各 3 种子），仅修复 `sac_idle_fix_dev.py` 第 121–141 行的两处装包一致性错误：',
        '1. 用真实公共流装包器 `a.select(g, st, "C", [("C", [], cap, 0)])` 替代手写模拟，补齐目标去重规则。',
        '2. 剩余分片判定改为严格同表示规则：`((u, k) not in used) or (used[(u, k)][0] == j and used[(u, k)][1] < left)`。',
        '',
        '不加入 C 方案价值比较，不扩训，不修改冻结主线或 37 个留出场景。原始 945 条记录全部 `atol=1e-9` 复现通过。',
        '',
        '| 版本 | 原 U | 修复后 U | ΔU (fixed-orig, 95% CI) | 原空发 | 修复后空发 | 修复后 dTX/dRX | 修复后 pEff |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for k, label in [('p0', 'P0-1'), ('p02', 'P0-2'), ('p1', 'P1')]:
        so, sf = stats[f'{k}_orig'], stats[f'{k}_fixed']
        df = stats[f'{k}_fixed_minus_orig']
        lines.append(
            f"| {label} | {so['mean'][0]:.4f} | {sf['mean'][0]:.4f} | "
            f"{df[0]:+.4f} [{df[1]:+.4f}, {df[2]:+.4f}] | "
            f"{so['unsent']}/{so['active_slots']} | {sf['unsent']}/{sf['active_slots']} | "
            f"{100*sf['dual']/sf['active_slots']:.1f}% / {100*sf['rx']/sf['active_slots']:.1f}% | "
            f"{sf['private']:.2f}% |"
        )
    (D / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'\nSaved {D / "result.json"} and {D / "report.md"}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
