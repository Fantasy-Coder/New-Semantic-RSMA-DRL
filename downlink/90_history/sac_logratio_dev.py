"""Small-scale teacher-free SAC with symmetric log power-ratio + sparsemax user selection.

Scope:
  - Strictly probe/urllc-headroom branch; zero edits to frozen files, zero holdout37 access.
  - ZERO teacher: no BC weights, no math-search labels, no Top-K candidate enumeration, no online refine.
  - Train split: tmp_2b_groups (35 snapshots, exact same train set as watch12 / hppo_curriculum).
  - Eval split:  21 dev scenes, frame 50 (same snapshots as fbl_reval_dev & drl_aging_probe_dev).
  - Action: squashed-Gaussian a in (-1, 1)^6 where:
      z = 6 * a[0]  ->  p_c = sigmoid(-z), p_p = 1 - p_c  (symmetric around p_c = p_p = 0.5)
      u_share = sparsemax(3 * a[1:1+U])  (exact zeros select active private users naturally)
  - Reward: pure step delta (100 * delta_utility), zero mode shaping or mixed-mode bonus.

Run: python -B -m downlink.sac_logratio_dev
"""
import json
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import hppo_gae as h_mod
from .dev6 import a, dev, single
from .core_helpers import sparse
from .qos_lexico_dev import eval_common_cand, eval_pm_cand, obs_fn, reference, utility

OUT = a.OUT / 'sac_logratio_dev'
OBS_DIM = 17
MAX_U = 5
ACT_DIM = 1 + MAX_U
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class ReplayBuffer:
    def __init__(self, cap=20000):
        self.cap = cap
        self.obs = np.zeros((cap, MAX_U, OBS_DIM), dtype=np.float32)
        self.nobs = np.zeros((cap, MAX_U, OBS_DIM), dtype=np.float32)
        self.mask = np.zeros((cap, MAX_U), dtype=np.float32)
        self.nmask = np.zeros((cap, MAX_U), dtype=np.float32)
        self.act = np.zeros((cap, ACT_DIM), dtype=np.float32)
        self.rew = np.zeros((cap, 1), dtype=np.float32)
        self.done = np.zeros((cap, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o, m, act, r, no, nm, d):
        i = self.ptr
        self.obs[i] = o
        self.mask[i] = m
        self.act[i] = act
        self.rew[i, 0] = r
        self.nobs[i] = no
        self.nmask[i] = nm
        self.done[i, 0] = d
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.size, size=batch)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.mask[idx]),
            torch.from_numpy(self.act[idx]),
            torch.from_numpy(self.rew[idx]),
            torch.from_numpy(self.nobs[idx]),
            torch.from_numpy(self.nmask[idx]),
            torch.from_numpy(self.done[idx]),
        )


def encode_obs_np(x, n_users):
    o = np.zeros((MAX_U, OBS_DIM), dtype=np.float32)
    m = np.zeros(MAX_U, dtype=np.float32)
    o[:n_users] = x[:n_users].numpy() if isinstance(x, torch.Tensor) else np.asarray(x[:n_users], dtype=np.float32)
    m[:n_users] = 1.0
    return o, m


class PermEncoder(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(OBS_DIM, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())

    def forward(self, obs, mask):
        # obs: (B, 5, 17), mask: (B, 5)
        h = self.enc(obs)  # (B, 5, hid)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        g = (h * mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom  # (B, 1, hid)
        return h, g.squeeze(1)


class Actor(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.pe = PermEncoder(hid)
        self.ratio_head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU())
        self.ratio_mu = nn.Linear(hid, 1)
        self.ratio_ls = nn.Linear(hid, 1)
        self.user_head = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU())
        self.user_mu = nn.Linear(hid, 1)
        self.user_ls = nn.Linear(hid, 1)
        # Strictly zero-biased initialization around z=0 (p_c = p_p = 0.5)
        nn.init.zeros_(self.ratio_mu.bias)
        nn.init.zeros_(self.user_mu.bias)

    def dist(self, obs, mask):
        h, g = self.pe(obs, mask)
        rg = self.ratio_head(g)
        rmu = self.ratio_mu(rg)
        rls = self.ratio_ls(rg).clamp(LOG_STD_MIN, LOG_STD_MAX)
        ug = self.user_head(torch.cat([h, g.unsqueeze(1).expand_as(h)], dim=-1))
        umu = self.user_mu(ug).squeeze(-1)
        uls = self.user_ls(ug).squeeze(-1).clamp(LOG_STD_MIN, LOG_STD_MAX)
        mu = torch.cat([rmu, umu], dim=-1)
        ls = torch.cat([rls, uls], dim=-1)
        return mu, ls

    def sample(self, obs, mask, greedy=False):
        mu, ls = self.dist(obs, mask)
        std = ls.exp()
        if greedy:
            u = mu
            act = torch.tanh(u)
            return act, None
        eps = torch.randn_like(mu)
        u = mu + std * eps
        act = torch.tanh(u)
        # Mask log_prob contribution of nonexistent vehicles
        amask = torch.cat([torch.ones((obs.shape[0], 1), device=obs.device), mask], dim=-1)
        logp_u = -0.5 * (((u - mu) / (std + 1e-8)) ** 2 + 2.0 * ls + np.log(2.0 * np.pi))
        logp_t = torch.log((1.0 - act * act).clamp(min=1e-6))
        logp = ((logp_u - logp_t) * amask).sum(dim=-1, keepdim=True)
        return act, logp


class Critic(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.pe = PermEncoder(hid)
        self.q = nn.Sequential(
            nn.Linear(hid + ACT_DIM, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, 1),
        )

    def forward(self, obs, mask, act):
        _, g = self.pe(obs, mask)
        amask = torch.cat([torch.ones((obs.shape[0], 1), device=obs.device), mask], dim=-1)
        return self.q(torch.cat([g, act * amask], dim=-1))


def action_to_power(act_np, n_users):
    """Map squashed action a in (-1, 1)^6 to RSMA power vector [p_c, p_1, ..., p_U]."""
    z = 6.0 * float(act_np[0])
    pc = 1.0 / (1.0 + np.exp(z))
    pp = 1.0 - pc
    # Sparsemax over valid vehicle logits
    logits = 3.0 * np.asarray(act_np[1:1 + n_users], dtype=np.float64)
    w_u = sparse(logits)
    p = np.zeros(n_users + 1, dtype=np.float64)
    if pc < 1e-3 or w_u.sum() < 1e-12:
        if w_u.sum() < 1e-12:
            p[0] = 1.0
        else:
            p[1:] = w_u / w_u.sum()
    elif pp < 1e-3:
        p[0] = 1.0
    else:
        p[0] = pc
        p[1:] = pp * (w_u / w_u.sum())
    ids = np.flatnonzero(p[1:] > 1e-12).tolist()
    if not ids:
        return p, [], 'C'
    return p, ids, ('M' if p[0] > 1e-12 else 'P')


def step_env(g, st, led, H, G, post, t, p, ids, mode):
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


def sac_update(actor, q1, q2, q1t, q2t, opt_a, opt_q, log_alpha, opt_al, buf, rng, batch=64, gamma=0.95, tau=0.02, target_ent=-4.0):
    obs, mask, act, rew, nobs, nmask, done = buf.sample(batch, rng)
    alpha = log_alpha.exp().detach()
    with torch.no_grad():
        na, nlogp = actor.sample(nobs, nmask)
        qt = torch.min(q1t(nobs, nmask, na), q2t(nobs, nmask, na)) - alpha * nlogp
        y = rew + (1.0 - done) * gamma * qt
    loss_q = F.mse_loss(q1(obs, mask, act), y) + F.mse_loss(q2(obs, mask, act), y)
    opt_q.zero_grad()
    loss_q.backward()
    opt_q.step()

    na, logp = actor.sample(obs, mask)
    qv = torch.min(q1(obs, mask, na), q2(obs, mask, na))
    loss_a = (alpha * logp - qv).mean()
    opt_a.zero_grad()
    loss_a.backward()
    opt_a.step()

    loss_al = -(log_alpha * (logp + target_ent).detach()).mean()
    opt_al.zero_grad()
    loss_al.backward()
    opt_al.step()

    for p, pt in zip(q1.parameters(), q1t.parameters()):
        pt.data.copy_(tau * p.data + (1.0 - tau) * pt.data)
    for p, pt in zip(q2.parameters(), q2t.parameters()):
        pt.data.copy_(tau * p.data + (1.0 - tau) * pt.data)


@torch.inference_mode()
def evaluate_dev(actor, dev_f50, model):
    actor.eval()
    u_list, g_list, n_list, pc_list, ms_list = [], [], [], [], []
    modes = {'C': 0, 'P': 0, 'M': 0}
    dual_tx = dual_rx = active_tot = 0
    ec_tot = ep_tot = 0
    for g in dev_f50:
        n_users = len(g)
        slots = a.slots(g)
        a.encode(model, g)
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
            p, ids, mode = action_to_power(act_t[0].numpy(), n_users)
            st, led, r, _ = step_env(g, st, led, H, G, post, t, p, ids, mode)
            ms_list.append((time.perf_counter() - t0) * 1000.0)
            modes[mode] += 1
            pc_list.append(float(p[0]))
            ec_tot += r.get('eff_c', 0)
            ep_tot += r.get('eff_p', 0)
            if r.get('sent_c', 0) > 0 and r.get('sent_p', 0) > 0:
                dual_tx += 1
            if r.get('rx_c', 0) > 0 and r.get('rx_p', 0) > 0:
                dual_rx += 1
        tab = reference(g)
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
        mean_pc=float(np.mean(pc_list)),
        ms_p50=float(np.percentile(ms_list, 50)),
        ms_p95=float(np.percentile(ms_list, 95)),
    )


def train_seed(seed, train_gs, dev_f50, model, episodes=300):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    actor = Actor(hid=64)
    q1 = Critic(hid=64)
    q2 = Critic(hid=64)
    q1t = Critic(hid=64); q1t.load_state_dict(q1.state_dict())
    q2t = Critic(hid=64); q2t.load_state_dict(q2.state_dict())
    log_alpha = torch.tensor(np.log(0.2), requires_grad=True)
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-3)
    opt_al = torch.optim.Adam([log_alpha], lr=5e-4)
    buf = ReplayBuffer(20000)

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
            if steps < 80:
                act_np = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
            else:
                with torch.no_grad():
                    at, _ = actor.sample(torch.from_numpy(o_np)[None], torch.from_numpy(m_np)[None])
                    act_np = at[0].numpy()
            p, ids, mode = action_to_power(act_np, n_users)
            st, led, r, _ = step_env(g, st, led, H, G, post, t, p, ids, mode)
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
            if steps >= 80 and buf.size >= 64:
                sac_update(actor, q1, q2, q1t, q2t, opt_a, opt_q, log_alpha, opt_al, buf, rng)
        if (ep + 1) in (100, 200, episodes):
            ev = evaluate_dev(actor, dev_f50, model)
            curve.append((ep + 1, ev['u100'], ev['modes'], ev['dual_tx_pct'], ev['mean_pc']))
            print(
                f"seed={seed} ep={ep+1:3d} ({time.time()-t_start:4.1f}s) | U={ev['u100']:.4f} "
                f"| gIoU={ev['giou']:.3f}% nIoU={ev['niou']:.3f}% | modes={ev['modes']} "
                f"| dualTX={ev['dual_tx_pct']:.1f}% | pEff={ev['priv_eff_pct']:.1f}% "
                f"| mean_pc={ev['mean_pc']:.3f} | P50/P95={ev['ms_p50']:.2f}/{ev['ms_p95']:.2f}ms",
                flush=True,
            )
    final_ev = evaluate_dev(actor, dev_f50, model)
    return dict(seed=seed, steps=steps, train_sec=time.time() - t_start, curve=curve, eval=final_ev)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with (h_mod.ROOT / 'tmp_2b_groups').open('rb') as f:
        train_gs = pickle.load(f)
    assert len(train_gs) == 35
    model, gs = dev()
    dev_f50 = [g for g in gs if g[0]['fr'] == 50]
    assert len(dev_f50) == 21
    print(f'Train snapshots: {len(train_gs)}, Dev frame-50 snapshots: {len(dev_f50)}', flush=True)

    results = []
    for s in (0, 1, 2):
        results.append(train_seed(s, train_gs, dev_f50, model, episodes=300))

    u_mean = float(np.mean([r['eval']['u100'] for r in results]))
    g_mean = float(np.mean([r['eval']['giou'] for r in results]))
    n_mean = float(np.mean([r['eval']['niou'] for r in results]))
    dtx_mean = float(np.mean([r['eval']['dual_tx_pct'] for r in results]))
    peff_mean = float(np.mean([r['eval']['priv_eff_pct'] for r in results]))
    pc_mean = float(np.mean([r['eval']['mean_pc'] for r in results]))
    ms50 = float(np.mean([r['eval']['ms_p50'] for r in results]))
    ms95 = float(np.mean([r['eval']['ms_p95'] for r in results]))
    print('\n=== 3-Seed Mean (teacher-free log-ratio SAC, zero search/refine, 21 dev scenes) ===', flush=True)
    print(
        f"U={u_mean:.4f} | gIoU={g_mean:.3f}% nIoU={n_mean:.3f}% | dualTX={dtx_mean:.1f}% "
        f"| pEff={peff_mean:.1f}% | mean_pc={pc_mean:.3f} | P50/P95={ms50:.2f}/{ms95:.2f}ms",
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
                    mean_pc=pc_mean, ms_p50=ms50, ms_p95=ms95,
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
