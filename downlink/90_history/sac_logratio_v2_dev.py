"""Teacher-free log-ratio Sparsemax SAC v2 (symmetric exact shutoff + bottleneck diagnostics).

Fixes the mathematical bug in v1 where z = 6*a[0] had min(p_p) = 0.00247 > 1e-3,
making pure Common (and pure Private) mathematically unreachable (modes C=0, P=0, M=105).

Now uses symmetric z = 8*a[0] (min p_p = min p_c = 0.000335 < 1e-3 -> both exact C and exact P reachable),
adds a diagnostic log comparing each SAC slot against pure Common on the exact same state,
and trains 3 seeds x 600 episodes (still strictly zero teacher, zero search, zero refine, zero bias).

Run: python -B -m downlink.sac_logratio_v2_dev
"""
import json
import time
import pickle
import numpy as np
import torch

from . import hppo_gae as h_mod
from .dev6 import a, dev, single
from .core_helpers import sparse
from .sac_logratio_dev import (
    ACT_DIM,
    Actor,
    Critic,
    ReplayBuffer,
    encode_obs_np,
    sac_update,
)
from .qos_lexico_dev import eval_common_cand, eval_pm_cand, obs_fn, reference, utility

OUT = a.OUT / 'sac_logratio_v2'


def action_to_power_v2(act_np, n_users):
    """Symmetric z in [-8, 8] with exact 1e-3 shutoff at BOTH ends (exact C and exact P reachable)."""
    z = 8.0 * float(act_np[0])
    pc = 1.0 / (1.0 + np.exp(z))
    pp = 1.0 - pc
    logits = 3.0 * np.asarray(act_np[1:1 + n_users], dtype=np.float64)
    w_u = sparse(logits)
    p = np.zeros(n_users + 1, dtype=np.float64)
    if pp < 1e-3 or w_u.sum() < 1e-12:
        p[0] = 1.0
        return p, [], 'C'
    if pc < 1e-3:
        p[1:] = w_u / w_u.sum()
        ids = np.flatnonzero(p[1:] > 1e-12).tolist()
        return p, ids, 'P'
    p[0] = pc
    p[1:] = pp * (w_u / w_u.sum())
    ids = np.flatnonzero(p[1:] > 1e-12).tolist()
    return p, ids, 'M'


def step_env_v2(g, st, led, H, G, post, t, p, ids, mode):
    h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
    if mode == 'C':
        c, w = eval_common_cand(h, var, S)
    else:
        c, w = eval_pm_cand(h, var, S, p, ids, mode)
    act = a.select(g, st, 'CPM', [c])
    if act is None:
        return st, led, {}, mode
    st2, led2, r = a.apply(st, led, act, 'CPM', w, G, t)
    return st2, led2, r, mode


@torch.inference_mode()
def evaluate_dev_v2(actor, dev_f50, model):
    actor.eval()
    u_list, g_list, n_list, pc_list, ms_list = [], [], [], [], []
    modes = {'C': 0, 'P': 0, 'M': 0}
    dual_tx = dual_rx = active_tot = 0
    ec_tot = ep_tot = out_c = out_p = 0
    # Diagnostic: how often does SAC's chosen action lose to pure Common on the exact same slot?
    slot_win_c = slot_tie_c = slot_lose_c = 0
    lose_by_mode = {'C': 0, 'P': 0, 'M': 0}
    lose_sum = 0.0
    for g in dev_f50:
        n_users = len(g)
        slots = a.slots(g)
        a.encode(model, g)
        tab = reference(g)
        st = a.empty(g)
        led = {}
        for t, (H, G, post) in enumerate(slots):
            t0 = time.perf_counter()
            x = obs_fn(g, st, H, t)
            if x is None:
                continue
            active_tot += 1
            o_np, m_np = encode_obs_np(x, n_users)
            act_t, _ = actor.sample(torch.from_numpy(o_np)[None], torch.from_numpy(m_np)[None], greedy=True)
            p, ids, mode = action_to_power_v2(act_t[0].numpy(), n_users)
            # Counterfactual pure Common on identical state/channel
            st_c, _, _, _ = step_env_v2(g, st, led, H, G, post, t, np.eye(n_users + 1)[0], [], 'C')
            u_c = float(100.0 * utility(tab, st_c[0]))

            st, led, r, _ = step_env_v2(g, st, led, H, G, post, t, p, ids, mode)
            ms_list.append((time.perf_counter() - t0) * 1000.0)
            u_s = float(100.0 * utility(tab, st[0]))
            d = u_s - u_c
            if d > 1e-6:
                slot_win_c += 1
            elif d < -1e-6:
                slot_lose_c += 1
                lose_by_mode[mode] += 1
                lose_sum += d
            else:
                slot_tie_c += 1
            modes[mode] += 1
            pc_list.append(float(p[0]))
            ec_tot += r.get('eff_c', 0)
            ep_tot += r.get('eff_p', 0)
            out_c += r.get('out_c', 0)
            out_p += r.get('out_p', 0)
            if r.get('sent_c', 0) > 0 and r.get('sent_p', 0) > 0:
                dual_tx += 1
            if r.get('rx_c', 0) > 0 and r.get('rx_p', 0) > 0:
                dual_rx += 1
        u_list.append(float(100.0 * utility(tab, st[0])))
        scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
        g_list.append(float(100.0 * np.mean([u for u, _ in scores])))
        nv = [v for _, v in scores if v is not None]
        if nv:
            n_list.append(float(100.0 * np.mean(nv)))
    actor.train()
    return dict(
        u100=float(np.mean(u_list)),
        giou=float(np.mean(g_list)),
        niou=float(np.mean(n_list)),
        modes=modes,
        dual_tx=dual_tx, dual_rx=dual_rx, active=active_tot,
        dual_tx_pct=100.0 * dual_tx / max(active_tot, 1),
        priv_eff_pct=100.0 * ep_tot / max(ec_tot + ep_tot, 1),
        out_c=out_c, out_p=out_p,
        mean_pc=float(np.mean(pc_list)),
        pc_p10_p50_p90=[float(x) for x in np.percentile(pc_list, [10, 50, 90])],
        slot_vs_common=dict(win=slot_win_c, tie=slot_tie_c, lose=slot_lose_c, lose_by_mode=lose_by_mode, lose_sum=float(lose_sum)),
        ms_p50=float(np.percentile(ms_list, 50)),
        ms_p95=float(np.percentile(ms_list, 95)),
    )


def train_seed_v2(seed, train_gs, dev_f50, model, episodes=600):
    torch.manual_seed(seed)
    rng = np.random.default_rng(2000 + seed)
    actor = Actor(hid=64)
    q1 = Critic(hid=64)
    q2 = Critic(hid=64)
    q1t = Critic(hid=64); q1t.load_state_dict(q1.state_dict())
    q2t = Critic(hid=64); q2t.load_state_dict(q2.state_dict())
    log_alpha = torch.tensor(np.log(0.2), requires_grad=True)
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-3)
    opt_al = torch.optim.Adam([log_alpha], lr=5e-4)
    buf = ReplayBuffer(30000)

    tabs = [reference(g) for g in train_gs]
    steps = 0
    curve = []
    t_start = time.time()
    for ep in range(episodes):
        gi = int(rng.integers(0, len(train_gs)))
        g = train_gs[gi]
        tab = tabs[gi]
        n_users = len(g)
        slots = h_mod.draws(g, 100 + (ep % 5))
        st = a.empty(g)
        led = {}
        u_prev = 0.0
        for t, (H, G, post) in enumerate(slots):
            x = obs_fn(g, st, H, t)
            if x is None:
                continue
            o_np, m_np = encode_obs_np(x, n_users)
            if steps < 100:
                act_np = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
            else:
                with torch.no_grad():
                    at, _ = actor.sample(torch.from_numpy(o_np)[None], torch.from_numpy(m_np)[None])
                    act_np = at[0].numpy()
            p, ids, mode = action_to_power_v2(act_np, n_users)
            st, led, r, _ = step_env_v2(g, st, led, H, G, post, t, p, ids, mode)
            u_cur = float(100.0 * utility(tab, st[0]))
            rew = u_cur - u_prev
            u_prev = u_cur
            done = 1.0 if t == 4 else 0.0
            nx = obs_fn(g, st, H, t + 1) if t < 4 else None
            if nx is None:
                no_np = np.zeros_like(o_np)
                nm_np = np.zeros_like(m_np)
                done = 1.0
            else:
                no_np, nm_np = encode_obs_np(nx, n_users)
            buf.add(o_np, m_np, act_np, rew, no_np, nm_np, done)
            steps += 1
            if steps >= 100 and buf.size >= 64:
                sac_update(actor, q1, q2, q1t, q2t, opt_a, opt_q, log_alpha, opt_al, buf, rng)
        if (ep + 1) in (150, 300, 450, episodes):
            ev = evaluate_dev_v2(actor, dev_f50, model)
            curve.append((ep + 1, ev['u100'], ev['modes'], ev['dual_tx_pct'], ev['mean_pc'], ev['slot_vs_common']))
            sc_v = ev['slot_vs_common']
            print(
                f"seed={seed} ep={ep+1:3d} ({time.time()-t_start:4.1f}s) | U={ev['u100']:.4f} "
                f"| gIoU={ev['giou']:.3f}% nIoU={ev['niou']:.3f}% | modes={ev['modes']} "
                f"| dualTX={ev['dual_tx_pct']:.1f}% | mean_pc={ev['mean_pc']:.3f} "
                f"| out={ev['out_c']}/{ev['out_p']} "
                f"| slot vs C (W/T/L)={sc_v['win']}/{sc_v['tie']}/{sc_v['lose']}",
                flush=True,
            )
    final_ev = evaluate_dev_v2(actor, dev_f50, model)
    return dict(seed=seed, steps=steps, train_sec=time.time() - t_start, curve=curve, eval=final_ev)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with (h_mod.ROOT / 'tmp_2b_groups').open('rb') as f:
        train_gs = pickle.load(f)
    model, gs = dev()
    dev_f50 = [g for g in gs if g[0]['fr'] == 50]

    results = []
    for s in (0, 1, 2):
        results.append(train_seed_v2(s, train_gs, dev_f50, model, episodes=600))

    u_mean = float(np.mean([r['eval']['u100'] for r in results]))
    g_mean = float(np.mean([r['eval']['giou'] for r in results]))
    n_mean = float(np.mean([r['eval']['niou'] for r in results]))
    dtx_mean = float(np.mean([r['eval']['dual_tx_pct'] for r in results]))
    peff_mean = float(np.mean([r['eval']['priv_eff_pct'] for r in results]))
    pc_mean = float(np.mean([r['eval']['mean_pc'] for r in results]))
    print('\n=== 3-Seed Mean (SAC v2, symmetric exact C/P shutoff, 600 eps) ===', flush=True)
    print(
        f"U={u_mean:.4f} | gIoU={g_mean:.3f}% nIoU={n_mean:.3f}% | dualTX={dtx_mean:.1f}% "
        f"| pEff={peff_mean:.1f}% | mean_pc={pc_mean:.3f}",
        flush=True,
    )
    print('Ref (same 21 dev scenes): Common=5.4599 | SDMA=5.2199 | Switch=5.5720 | RSMA=5.6200 | pair_v2_K5r=5.6148', flush=True)

    out_path = OUT / 'summary.json'
    out_path.write_text(
        json.dumps(
            dict(
                mean=dict(
                    u100=u_mean, giou=g_mean, niou=n_mean,
                    dual_tx_pct=dtx_mean, priv_eff_pct=peff_mean,
                    mean_pc=pc_mean,
                ),
                seeds=results,
            ),
            indent=2,
        ),
        encoding='utf-8',
    )
    print(f'Saved {out_path}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
