"""P1: Strictly isolated single-variable fix for Critic per-vehicle state-action binding.

ONLY change vs downlink/sac_masked_perm_p02.py (P0-2, daf9287):
  Replace Critic (which pooled vehicle features BEFORE concatenating per-vehicle actions)
  with BoundCritic, which binds each vehicle's observation obs_i directly with its own
  action logit a_{1+i} (and the global split logit a_0) BEFORE masked mean pooling.
  This guarantees both exact per-vehicle state-action binding and exact Critic
  permutation invariance under simultaneous permutation of (obs, mask, act[1:]).

Everything else is held 100% identical to P0-2:
  - Fixed next-state CSI slots[t+1][0]
  - Permutation-invariant 17-dim features obs_perm_invariant
  - Identical Actor(hid=64), ReplayBuffer(30000), batch=64
  - 3 seeds (0, 1, 2), 800 episodes, lr=1e-3, alpha=0.05, target_ent=-2.0, gamma=1.0, tau=0.02
  - Same aligned 5-slot reward, same mask_and_renorm repair
  - Explicit Actor equivariance + Critic invariance checks on reversed vehicle order
  - Saves all 3 actor checkpoints to downlink/audit/sac_masked_p1_critic/

Run: python -B -m downlink.sac_masked_critic_p1
"""
import json
import time
import numpy as np
import torch
import torch.nn as nn

from . import hppo_gae as h_mod
from .dev6 import single, read
from .sac_aligned import Actor, ReplayBuffer, ACT_DIM, OUT as ALIGNED_OUT, encode_obs_np, inputs, sac_update
from .sac_aligned_eval import summarize
from .sac_logratio_dev import OBS_DIM
from .sac_idle_fix_dev import execute_repaired
from .sac_masked_nextstate_p0 import OUT as P01_OUT, paired_stats
from .sac_masked_perm_p02 import OUT as P02_OUT, check_actor_equivariance, evaluate_p02, obs_perm_invariant
from .qos_lexico_dev import a, reference, utility

OUT = a.OUT / 'sac_masked_p1_critic'


class BoundCritic(nn.Module):
    """Permutation-invariant Critic that binds (obs_i, a_0, a_{1+i}) before pooling."""

    def __init__(self, hid=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(OBS_DIM + 2, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
        )
        self.q = nn.Sequential(
            nn.Linear(hid + 1, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, 1),
        )

    def forward(self, obs, mask, act):
        # obs: (B, 5, 17), mask: (B, 5), act: (B, 6)
        a0 = act[:, :1]  # (B, 1) global C/P power-split logit
        au = act[:, 1:].unsqueeze(-1)  # (B, 5, 1) per-vehicle private logit
        a0_exp = a0.unsqueeze(1).expand(-1, obs.shape[1], -1)  # (B, 5, 1)
        h = self.enc(torch.cat([obs, a0_exp, au], dim=-1))  # (B, 5, hid)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        g = (h * mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom  # (B, 1, hid)
        return self.q(torch.cat([g.squeeze(1), a0], dim=-1))


@torch.inference_mode()
def check_critic_invariance(q_net, groups, model, seed):
    """Verify BoundCritic Q-value is invariant to reversing vehicle order in (obs, act[1:])."""
    q_net.eval()
    rng = np.random.default_rng(7000 + seed)
    max_diff = 0.0
    checked = 0
    for g in groups:
        slots = a.slots(g)
        a.encode(model, g)
        st = a.empty(g)
        H = slots[0][0]
        x = obs_perm_invariant(g, st, H, 0)
        if x is None:
            continue
        n = len(g)
        o, m = encode_obs_np(x, n)
        act = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
        q1 = float(q_net(torch.from_numpy(o)[None], torch.from_numpy(m)[None], torch.from_numpy(act)[None]).item())
        rev_idx = list(range(n - 1, -1, -1))
        o_rev = np.zeros_like(o)
        o_rev[:n] = o[rev_idx]
        act_rev = act.copy()
        act_rev[1:1 + n] = act[1:1 + n][rev_idx]
        q2 = float(q_net(torch.from_numpy(o_rev)[None], torch.from_numpy(m)[None], torch.from_numpy(act_rev)[None]).item())
        max_diff = max(max_diff, abs(q1 - q2))
        checked += 1
    q_net.train()
    return dict(checked=checked, max_abs_diff=float(max_diff))


def train_seed(seed, train_gs, dev_gs, model, episodes=800):
    torch.manual_seed(seed)
    rng = np.random.default_rng(3000 + seed)
    actor = Actor(hid=64)
    q1 = BoundCritic(hid=64)
    q2 = BoundCritic(hid=64)
    q1t = BoundCritic(hid=64); q1t.load_state_dict(q1.state_dict())
    q2t = BoundCritic(hid=64); q2t.load_state_dict(q2.state_dict())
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
            x = obs_perm_invariant(g, st, H, t)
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
            nx = obs_perm_invariant(g, st, slots[t + 1][0], t + 1) if t < 4 else None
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
            ev, _ = evaluate_p02(actor, dev_gs, model, seed)
            curve.append((ep + 1, ev['mean'][0], ev['modes'], ev['dual'], ev['rx'], ev['unsent'], ev['private'], ev['repair_total']))
            print(
                f"seed={seed} ep={ep+1:3d} ({time.time()-t0:4.1f}s) | U={ev['mean'][0]:.4f} "
                f"| gIoU={ev['mean'][1]:.3f}% nIoU={ev['mean'][2]:.3f}% "
                f"| modes={ev['modes']} | idle={ev['unsent']}/{ev['active_slots']} "
                f"| dTX={100*ev['dual']/ev['active_slots']:.1f}% dRX={100*ev['rx']/ev['active_slots']:.1f}% "
                f"| pEff={ev['private']:.2f}% | rep={ev['repair_total']} {ev['repairs']}",
                flush=True,
            )

    eq_check = check_actor_equivariance(actor, dev_gs, model)
    q_inv = check_critic_invariance(q1, dev_gs, model, seed)
    print(f"  [equivariance seed={seed}] actor_max_diff={eq_check['max_abs_diff']:.2e} | critic_max_diff={q_inv['max_abs_diff']:.2e}", flush=True)
    ckpt_path = OUT / f'sac_p1_{seed}.pt'
    torch.save(actor.state_dict(), ckpt_path)
    final_ev, final_rows = evaluate_p02(actor, dev_gs, model, seed)
    return dict(seed=seed, steps=steps, train_sec=time.time() - t0, equivariance=eq_check, critic_invariance=q_inv, curve=curve, eval=final_ev, rows=final_rows)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    train_gs, dev_gs, model = inputs()
    aligned_rows = read(ALIGNED_OUT / 'rows.json')
    p01_rows = read(P01_OUT / 'rows.json')
    p02_rows = read(P02_OUT / 'rows.json')
    ref_means = {k: float(np.mean([r[5] for r in aligned_rows[k]])) for k in ('Common', 'RSMA', 'pair_v2')}
    ref_means['p01'] = float(np.mean([r[5] for r in p01_rows]))
    ref_means['p02'] = float(np.mean([r[5] for r in p02_rows]))
    print(
        f"Refs: Common={ref_means['Common']:.4f} | P0-1={ref_means['p01']:.4f} "
        f"| P0-2={ref_means['p02']:.4f} | BC+PPO={ref_means['pair_v2']:.4f} | RSMA={ref_means['RSMA']:.4f}",
        flush=True,
    )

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
    agg['vs_p01'] = paired_stats(all_rows, p01_rows, dev_gs)
    agg['vs_p02'] = paired_stats(all_rows, p02_rows, dev_gs)

    print('\n=== P1 Aggregate (BoundCritic + P0-2 + P0-1, 800 eps, 3 seeds) ===', flush=True)
    print(
        f"U={agg['mean'][0]:.4f} | gIoU={agg['mean'][1]:.3f}% nIoU={agg['mean'][2]:.3f}% "
        f"| idle={agg['unsent']}/{agg['active_slots']} | rep={agg['repair_total']} "
        f"| dTX={100*agg['dual']/agg['active_slots']:.1f}% dRX={100*agg['rx']/agg['active_slots']:.1f}% "
        f"| pEff={agg['private']:.2f}%",
        flush=True,
    )
    print(f"vs Common: mean={agg['vs_common']['mean']:+.4f} CI95={[round(x, 4) for x in agg['vs_common']['ci95']]} W/T/L={agg['vs_common']['wtl']}", flush=True)
    print(f"vs P0-1:   mean={agg['vs_p01']['mean']:+.4f} CI95={[round(x, 4) for x in agg['vs_p01']['ci95']]} W/T/L={agg['vs_p01']['wtl']}", flush=True)
    print(f"vs P0-2:   mean={agg['vs_p02']['mean']:+.4f} CI95={[round(x, 4) for x in agg['vs_p02']['ci95']]} W/T/L={agg['vs_p02']['wtl']}", flush=True)

    out_path = OUT / 'summary.json'
    out_path.write_text(json.dumps(dict(refs=ref_means, aggregate=agg, seeds=seed_summaries), indent=2), encoding='utf-8')
    (OUT / 'rows.json').write_text(json.dumps(all_rows), encoding='utf-8')
    print(f'Saved {out_path}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
