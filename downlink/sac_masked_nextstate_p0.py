"""P0-1: Strictly isolated single-variable fix of next-state CSI bug in sac_masked_s3.

ONLY change vs downlink/sac_masked_s3.py:
  Line 135:  nx = obs_fn(g, st, H, t + 1)                [OLD - stale slot-t CSI]
         ->  nx = obs_fn(g, st, slots[t + 1][0], t + 1)  [NEW - true slot-(t+1) CSI]

Everything else is held 100% identical:
  - 3 seeds (0, 1, 2), 800 episodes, lr, alpha=0.05, target_ent=-2.0, gamma=1.0, tau=0.02
  - Same Actor, Critic, ReplayBuffer, aligned 5-slot reward, mask_and_renorm
  - Same 35 train snapshots (tmp_2b_groups), same 21 dev frame-50 evaluation snapshots
  - Saves all 3 actor checkpoints to downlink/audit/sac_masked_p0_nextstate/

Run: python -B -m downlink.sac_masked_nextstate_p0
"""
from collections import Counter
import json
import time
import numpy as np
import torch
from scipy.stats import t as student

from . import hppo_gae as h_mod
from .dev6 import single, read
from .sac_aligned import Actor, Critic, ReplayBuffer, ACT_DIM, OUT as ALIGNED_OUT, encode_obs_np, inputs, obs_fn, sac_update
from .sac_aligned_eval import summarize
from .sac_idle_fix_dev import action_to_power_masked, execute_repaired
from .sac_masked_s3 import OUT as S3_OUT
from .qos_lexico_dev import a, clock, eval_common_cand, eval_pm_cand, reference, utility

OUT = a.OUT / 'sac_masked_p0_nextstate'


@torch.inference_mode()
def evaluate_masked_p0(actor, groups, model, seed):
    actor.eval()
    rows = []
    unsent = 0
    active_tot = 0
    modes = {'C': 0, 'P': 0, 'M': 0}
    repairs = Counter()
    for g in groups:
        slots = a.slots(g)
        a.encode(model, g)
        tab = reference(g)
        st = a.empty(g)
        led = {}
        for t, (H, G, post) in enumerate(slots):
            start = clock()
            active = any(
                o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
                for s, d in zip(g, st[0])
                for k, o in s['o'].items()
                for j in (1, 2)
                if j > d.get(k, 0)
            )
            act = w = None
            if active:
                active_tot += 1
                x = obs_fn(g, st, H, t)
                o, m = encode_obs_np(x, len(g))
                z, _ = actor.sample(torch.from_numpy(o)[None], torch.from_numpy(m)[None], greedy=True)
                h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
                orders = a.ref.build_orders_v2(g, *st, (1, 2), 'nofb_rel')
                valid_mask = [bool(orders[u + 1]) for u in range(len(g))]
                p0, ids0, m0 = action_to_power_masked(z[0].numpy(), len(g), 'v2', valid_mask)
                c0, _ = eval_common_cand(h, var, S) if not ids0 else eval_pm_cand(h, var, S, p0, ids0, m0)
                a0 = a.select(g, st, 'CPM', [c0])

                act, w, cand = execute_repaired(g, st, h, var, S, z[0].numpy(), 'v2', 'mask_and_renorm')
                if act is None:
                    unsent += 1
                else:
                    modes[cand[0]] += 1
                    if a0 is None:
                        repairs[f'{m0}->{cand[0]}'] += 1
            a.wire(g, act)
            ms = (clock() - start) / 1e6
            st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
            scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
            rows.append([
                g[0]['sc'], g[0]['fr'], seed, 0, t,
                100.0 * utility(tab, st[0]),
                100.0 * np.mean([u for u, _ in scores]),
                100.0 * np.mean([v for _, v in scores if v is not None]),
                ms if active else 0.0, 0,
                *[r.get(k, 0) for k in ['sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p']],
                len(g),
            ])
    actor.train()
    s = summarize(rows)
    s['unsent'] = unsent
    s['active_slots'] = active_tot
    s['modes'] = modes
    s['repairs'] = dict(repairs)
    s['repair_total'] = int(sum(repairs.values()))
    return s, rows


def train_seed(seed, train_gs, dev_gs, model, episodes=800):
    torch.manual_seed(seed)
    rng = np.random.default_rng(3000 + seed)
    actor = Actor(hid=64)
    q1 = Critic(hid=64)
    q2 = Critic(hid=64)
    q1t = Critic(hid=64); q1t.load_state_dict(q1.state_dict())
    q2t = Critic(hid=64); q2t.load_state_dict(q2.state_dict())
    log_alpha = torch.tensor(np.log(0.05), requires_grad=True)
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-3)
    opt_al = torch.optim.Adam([log_alpha], lr=3e-4)
    buf = ReplayBuffer(30000)

    tabs = [reference(g) for g in train_gs]
    steps = 0
    curve = []
    t0 = time.time()
    for ep in range(episodes):
        gi = int(rng.integers(0, len(train_gs)))
        g = train_gs[gi]
        tab = tabs[gi]
        n_users = len(g)
        slots = h_mod.draws(g, 100 + (ep % 5))
        st = a.empty(g)
        led = {}
        for t, (H, G, post) in enumerate(slots):
            x = obs_fn(g, st, H, t)
            if x is None:
                break
            o_np, m_np = encode_obs_np(x, n_users)
            if steps < 100:
                act_np = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
            else:
                with torch.no_grad():
                    at, _ = actor.sample(torch.from_numpy(o_np)[None], torch.from_numpy(m_np)[None])
                    act_np = at[0].numpy()
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            act, w, _ = execute_repaired(g, st, h, var, S, act_np, 'v2', 'mask_and_renorm')
            st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
            u_cur = 100.0 * utility(tab, st[0])
            # SINGLE-VARIABLE FIX: use next slot's estimated CSI slots[t + 1][0], NOT stale H
            nx = obs_fn(g, st, slots[t + 1][0], t + 1) if t < 4 else None
            if nx is None:
                rew = float(u_cur * (5 - t) / 5.0)
                done = 1.0
                no_np = np.zeros_like(o_np)
                nm_np = np.zeros_like(m_np)
            else:
                rew = float(u_cur / 5.0)
                done = 0.0
                no_np, nm_np = encode_obs_np(nx, n_users)
            buf.add(o_np, m_np, act_np, rew, no_np, nm_np, done)
            steps += 1
            if steps >= 100 and buf.size >= 64:
                sac_update(actor, q1, q2, q1t, q2t, opt_a, opt_q, log_alpha, opt_al, buf, rng,
                           batch=64, gamma=1.0, tau=0.02, target_ent=-2.0)
            if done:
                break
        if (ep + 1) in (200, 400, 600, episodes):
            ev, _ = evaluate_masked_p0(actor, dev_gs, model, seed)
            curve.append((ep + 1, ev['mean'][0], ev['modes'], ev['dual'], ev['rx'], ev['unsent'], ev['private'], ev['repair_total']))
            print(
                f"seed={seed} ep={ep+1:3d} ({time.time()-t0:4.1f}s) | U={ev['mean'][0]:.4f} "
                f"| gIoU={ev['mean'][1]:.3f}% nIoU={ev['mean'][2]:.3f}% "
                f"| modes={ev['modes']} | idle={ev['unsent']}/{ev['active_slots']} "
                f"| dTX={100*ev['dual']/ev['active_slots']:.1f}% dRX={100*ev['rx']/ev['active_slots']:.1f}% "
                f"| pEff={ev['private']:.2f}% | rep={ev['repair_total']} {ev['repairs']}",
                flush=True,
            )

    ckpt_path = OUT / f'sac_p0_{seed}.pt'
    torch.save(actor.state_dict(), ckpt_path)
    final_ev, final_rows = evaluate_masked_p0(actor, dev_gs, model, seed)
    return dict(seed=seed, steps=steps, train_sec=time.time() - t0, curve=curve, eval=final_ev, rows=final_rows)


def paired_stats(rows_a, rows_b, groups):
    diffs = np.array([
        float(np.mean([r[5] for r in rows_a if r[0] == g[0]['sc']]))
        - float(np.mean([r[5] for r in rows_b if r[0] == g[0]['sc']]))
        for g in groups
    ])
    n = len(diffs)
    se = diffs.std(ddof=1) / np.sqrt(n)
    half = float(student.ppf(0.975, n - 1) * se)
    m = float(diffs.mean())
    return dict(
        mean=m,
        ci95=[m - half, m + half],
        wtl=[int((diffs > 1e-9).sum()), int((np.abs(diffs) <= 1e-9).sum()), int((diffs < -1e-9).sum())],
    )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    train_gs, dev_gs, model = inputs()
    aligned_rows = read(ALIGNED_OUT / 'rows.json')
    s3_rows = read(S3_OUT / 'rows.json')
    ref_means = {k: float(np.mean([r[5] for r in aligned_rows[k]])) for k in ('Common', 'RSMA', 'pair_v2')}
    ref_means['sac_masked_s3'] = float(np.mean([r[5] for r in s3_rows]))
    print(f"Refs: Common={ref_means['Common']:.4f} | s3(stale-H)={ref_means['sac_masked_s3']:.4f} | BC+PPO={ref_means['pair_v2']:.4f} | RSMA={ref_means['RSMA']:.4f}", flush=True)

    all_rows = []
    seed_summaries = []
    for s in (0, 1, 2):
        res = train_seed(s, train_gs, dev_gs, model, episodes=800)
        all_rows.extend(res['rows'])
        seed_summaries.append({k: v for k, v in res.items() if k != 'rows'})

    agg = summarize(all_rows)
    agg['unsent'] = int(sum(r['eval']['unsent'] for r in seed_summaries))
    agg['active_slots'] = int(sum(r['eval']['active_slots'] for r in seed_summaries))
    agg['repair_total'] = int(sum(r['eval']['repair_total'] for r in seed_summaries))
    agg['vs_common'] = paired_stats(all_rows, aligned_rows['Common'], dev_gs)
    agg['vs_s3'] = paired_stats(all_rows, s3_rows, dev_gs)

    print('\n=== P0-1 Aggregate (Fixed next-state CSI, 800 eps, 3 seeds, 21 dev scenes) ===', flush=True)
    print(
        f"U={agg['mean'][0]:.4f} | gIoU={agg['mean'][1]:.3f}% nIoU={agg['mean'][2]:.3f}% "
        f"| idle={agg['unsent']}/{agg['active_slots']} | rep={agg['repair_total']} "
        f"| dTX={100*agg['dual']/agg['active_slots']:.1f}% dRX={100*agg['rx']/agg['active_slots']:.1f}% "
        f"| pEff={agg['private']:.2f}%",
        flush=True,
    )
    print(f"vs Common:       mean={agg['vs_common']['mean']:+.4f} CI95={[round(x, 4) for x in agg['vs_common']['ci95']]} W/T/L={agg['vs_common']['wtl']}", flush=True)
    print(f"vs s3 (stale H): mean={agg['vs_s3']['mean']:+.4f} CI95={[round(x, 4) for x in agg['vs_s3']['ci95']]} W/T/L={agg['vs_s3']['wtl']}", flush=True)

    out_path = OUT / 'summary.json'
    out_path.write_text(json.dumps(dict(refs=ref_means, aggregate=agg, seeds=seed_summaries), indent=2), encoding='utf-8')
    (OUT / 'rows.json').write_text(json.dumps(all_rows), encoding='utf-8')
    print(f'Saved {out_path}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
