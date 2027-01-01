"""Phase 1 of 3-module joint ablation: zero-retrain precheck + seed-0 independent training validation.

Strictly DEV + TRAIN only (zero holdout37 access, zero edits to frozen checkpoints/results/physics):
  - Stage 0 (zero-retrain, seed 0 on DEV):
      Switch (frozen mask m=2), SDMA (frozen mask m=0,2, up to 5 unique private subsets)
  - Stage 1 (matched seed-0 independent BC + paired PPO training on 7 train scenes / 35 snaps):
      1. Full-2D-zlib + RSMA + BC/PPO  (levels=(4,), sem_mode='full', clean lvl4 features)
      2. NoFB-Rel + Switch + BC/PPO    (pol='CP', m in {0,1}, zero Mixed, zero refine)
      3. NoFB-Rel + SDMA + BC/PPO      (pol='P',  m in {1},   zero Common fallback, unique <=5 cands)

Always enters dv.single(), asserts frozen PT/N, reconciles Full seed-0 against frozen dev6/rows.json,
and asserts zero mode/fallback leakage. Writes strictly to downlink/audit/joint_ablation_p1/.

Run: python -B -m downlink.joint_ablation_p1
"""
import collections
import copy
import json
import pickle
import time
import numpy as np
import torch
import torch.nn.functional as F

from . import dev6 as dv
from . import fast2 as f2
from . import hppo_gae as h
from . import qos_lexico_dev as q
from . import qos_requests as qs
from .alpha_fair import a
from .driving_objective import reference, utility
from .holdout37_supplement import fit_level4_predictor
from .stage2_equiv_accel import COUNT, LINK, MODE_OH, OFF
from .step2b import draws, mask, power

OUT = a.OUT / 'joint_ablation_p1'
EXPECTED_PT = 0.0022606977883586218
EXPECTED_NOISE = 5.6920997883030825e-15


def observe_lvl4(g, state, H, t):
    """Clean 12-dim feature builder for Full-2D-zlib (levels=(4,)): zero box(1)/hull(2) leakage."""
    n = len(g)
    X = np.zeros((5, 12), np.float32)
    norms = np.linalg.norm(H, axis=1)
    hn = H / norms[:, None]
    corr = np.abs(hn @ hn.conj().T)
    np.fill_diagonal(corr, 0)
    sets = []
    for i, s in enumerate(g):
        d = state[0][i]
        p = state[1][i]
        keys = set()
        total = bits = best = left = 0.0
        for k, o in s['o'].items():
            old = d.get(k, 0)
            y = o['base']
            rel = o['rel']
            if old >= 4 or rel <= 0:
                continue
            g4 = (y[4] - y[old]) * rel
            if g4 <= 0:
                continue
            keys.add(k)
            total += g4
            best = max(best, g4)
            bits += o['c'][4] + 48 - p.get((k, 4), 0)
            left += p.get((k, 4), 0)
        sets.append(keys)
        X[i, :10] = [
            1, len(keys) / 10, total * 8, 0.0, best * 25, bits / 4000, left / 500,
            (10 * np.log10(a.PT * norms[i] ** 2 / a.NOISE) - 40) / 20,
            corr[i].max(), corr[i].mean(),
        ]
    if not any(sets):
        return None
    seen = collections.Counter(k for ks in sets for k in ks)
    for i, ks in enumerate(sets):
        X[i, 10] = sum(seen[k] > 1 for k in ks) / max(len(ks), 1)
        X[i, 11] = t / 4
    return torch.cat([torch.from_numpy(X), torch.tensor(np.pad(corr, ((0, 5 - n),) * 2), dtype=torch.float32)], 1)


def set_lvl4_semantics(g, model_frozen, model_4out):
    """Attach exact level-4 predictions without touching box/hull decisions."""
    obs = [o for s in g for o in s['o'].values()]
    X = np.array([o['f'][:6] for o in obs], dtype=np.float32)
    dv_arr = np.array([o['motion'] for o in obs])
    d_pos, v_vel = dv_arr[:, 0], dv_arr[:, 1]
    t_cpa = np.clip(-(d_pos * v_vel).sum(1) / np.maximum((v_vel * v_vel).sum(1), 1e-9), 0, 2)
    rel = np.maximum(0.0, 1.0 - np.linalg.norm(d_pos + t_cpa[:, None] * v_vel, axis=1) / 30.0)
    pf = model_frozen.predict(X)
    p4 = model_4out.predict(X)
    for o, yf, y4, r in zip(obs, pf, p4, rel):
        o['base'] = {0: 0.0, 1: float(yf[1]), 2: float(yf[2]), 4: float(y4[3])}
        o['rel'] = float(r)


def ref_full_lvl4(g):
    """Exact driving_objective.reference extended to include level=4 for Full-2D-zlib."""
    from .joint_screen import score
    tables = []
    for s in g:
        boxes = dict.fromkeys(s['o'], 1)
        table = {}
        for k, o in s['o'].items():
            vals = {lvl: score(s, boxes | {k: lvl}) for lvl in (0, 1, 2, 4)}
            table[k] = {lvl: float(o['rel'] * (vals[lvl] - vals[0])) for lvl in (0, 1, 2, 4)}
        tables.append(table)
    return tables


def utility_lvl4(tables, done):
    """Exact driving_objective.utility for dicts containing level=4."""
    return float(np.mean([sum(tab[k][level] for k, level in ch.items())
                          for tab, ch in zip(tables, done, strict=True)]))


def select_variant(g, st, pol, cs, variant):
    if variant == 'full_lvl4':
        return a.ref.select_rsma_action(g, st, cs, 'CPM', (4,), 'full')
    return a.select(g, st, pol, cs)


def forward_masked(net, x, allowed_modes, j=None, z=None, greedy=False):
    """Exact Policy.forward with hard masking of disallowed modes."""
    f = net.enc(x[:, :, :12]) * x[:, :, :1]
    n = x[:, :, 0].sum(1, keepdim=True)
    pooled = f.sum(1) / n
    active = x[:, :, 1] > 0
    valid = active[:, :, None] & active[:, None, :] & OFF
    compat = (1 - x[:, :, 12:]) * valid
    ctx = torch.cat([
        n / 5, active.float().mean(1, keepdim=True),
        compat.amax((1, 2))[:, None],
        (compat.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1))[:, None],
    ], 1)
    lm = net.mode(torch.cat([pooled, ctx], 1))
    mode_mask = torch.full((3,), -1e9, dtype=torch.float32)
    for mm in allowed_modes:
        mode_mask[mm] = 0.0
    lm = lm + mode_mask[None, :]

    def pick(l):
        return l.argmax(1) if greedy else torch.multinomial(l.softmax(1), 1).flatten()

    m = pick(lm) if j is None else h.MT[j].long()
    assert all(int(mm.item()) in allowed_modes for mm in m), f'disallowed mode sampled: {m}'
    mode = F.one_hot(m, 3).float()
    count = h.U.sum(1)
    groups = (h.U @ f) / count[:, None]
    corr = x[:, :, 12:]
    pair = ((h.U @ corr) * h.U).sum(2) / (count * (count - 1)).clamp_min(1)
    extra = torch.stack([count.expand_as(pair) / 5, pair], 2)
    lg = net.group(torch.cat([groups, mode[:, None].expand(-1, 31, -1), extra], 2)).squeeze(2)
    lg = lg.masked_fill((x[:, :, 1] <= 0).float() @ h.U.T > 0, -1e9)
    if j is None:
        j = torch.where(m == 0, torch.zeros_like(m), 1 + pick(lg) + 31 * (m == 2))
    b = torch.arange(len(x))
    q_idx = (j - 1) % 31
    if (m != 0).any():
        assert (lg[b, q_idx][m != 0] > -1e8).all()
    chosen = torch.cat([groups[b, q_idx], mode], 1)
    alpha = net.alpha(torch.cat([pooled, chosen, extra[b, q_idx]], 1))
    link = (corr @ h.UT[j, :, None]) / count[q_idx, None, None]
    v = net.private(torch.cat([f, chosen[:, None].expand(-1, 5, -1), link], 2)).squeeze(2)
    mu = torch.cat([alpha, v], 1)
    if greedy:
        return j, mu, None, None
    logs = net.log_std.clamp(-4, 1)[[0, 1, 1, 1, 1, 1]]
    if z is None:
        z = mu + logs.exp() * torch.randn_like(mu)
    lp = lm.log_softmax(1)[b, m] + (m != 0) * lg.log_softmax(1)[b, q_idx]
    lp = lp - ((0.5 * ((z - mu) / logs.exp()) ** 2 + logs) * mask(j)).sum(1)
    net.hm = -(lm.softmax(1) * lm.log_softmax(1)).sum(1).mean()
    net.hg = (-(lg.softmax(1) * lg.log_softmax(1)).sum(1) * (m != 0)).mean()
    net.hz = (logs * mask(j)).sum(1).mean()
    return j, z, lp, net.critic(pooled.detach()).flatten()


@torch.inference_mode()
def learned_topk_masked(net, x, K, allowed_modes):
    """Batched Top-K candidate generator respecting allowed_modes with zero duplicates."""
    non_c_modes = tuple(mm for mm in allowed_modes if mm in (1, 2))
    include_common = (0 in allowed_modes)
    k_non_c = max(K - 1, 0) if include_common else K

    f = net.enc(x[:, :, :12]) * x[:, :, :1]
    n = x[:, :, 0].sum(1, keepdim=True)
    pooled = f.sum(1) / n
    active = x[:, :, 1] > 0
    valid = active[:, :, None] & active[:, None, :] & OFF
    compat = (1 - x[:, :, 12:]) * valid
    ctx = torch.cat([
        n / 5, active.float().mean(1, keepdim=True),
        compat.amax((1, 2))[:, None],
        (compat.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1))[:, None],
    ], 1)
    lm = net.mode(torch.cat([pooled, ctx], 1))
    mode_mask = torch.full((3,), -1e9, dtype=torch.float32)
    for mm in allowed_modes:
        mode_mask[mm] = 0.0
    lmp = (lm + mode_mask[None, :]).log_softmax(1)[0]

    count = COUNT
    groups = (h.U @ f) / count[:, None]
    corr = x[:, :, 12:]
    pair = ((h.U @ corr) * h.U).sum(2) / (count * (count - 1)).clamp_min(1)
    extra = torch.stack([count.expand_as(pair) / 5, pair], 2)
    bad = (x[:, :, 1] <= 0).float() @ h.U.T > 0
    valid_idx = (~bad[0]).tolist()

    cands = []
    for m_idx in non_c_modes:
        m_oh = MODE_OH[m_idx][None, None, :].expand(1, 31, 3)
        lg = net.group(torch.cat([groups, m_oh, extra], 2)).squeeze(2)
        lg = lg.masked_fill(bad, -1e9)
        lgp = lg.log_softmax(1)[0].tolist()
        base_j = 1 + (31 if m_idx == 2 else 0)
        for q_idx in range(31):
            if valid_idx[q_idx]:
                cands.append((float(lmp[m_idx]) + lgp[q_idx], base_j + q_idx, m_idx, q_idx))
    cands.sort(key=lambda z: -z[0])
    top = cands[:k_non_c]
    # Hard uniqueness guarantee
    assert len({t[1] for t in top}) == len(top), 'duplicate candidate j_id!'
    if not top:
        return []

    M = len(top)
    j_ids = [t[1] for t in top]
    m_t = torch.tensor([t[2] for t in top], dtype=torch.long)
    q_t = torch.tensor([t[3] for t in top], dtype=torch.long)
    j_t = torch.tensor(j_ids, dtype=torch.long)
    mode_oh = MODE_OH[m_t]
    cc = torch.cat([groups[0, q_t], mode_oh], 1)
    alpha = net.alpha(torch.cat([pooled.expand(M, -1), cc, extra[0, q_t]], 1))
    links = (corr.expand(M, -1, -1) @ LINK[j_t]) / count[q_t, None, None]
    v = net.private(torch.cat([f.expand(M, -1, -1), cc[:, None, :].expand(M, 5, -1), links], 2)).squeeze(2)
    mus = torch.cat([alpha, v], 1).numpy()
    return [(j_ids[i], mus[i]) for i in range(M)]


def decide_variant(g, state, H, post, t, j, z, variant, pol, allow_common_fallback):
    """Single-action execution for PPO training with explicit zero-Common-fallback guarantee for SDMA."""
    h_ch, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
    p, ids = power(j, z, len(g))
    tries = 2 if allow_common_fallback else 1
    for back in range(tries):
        if not ids:
            assert allow_common_fallback, 'SDMA attempted Common action!'
            desc, cap, W = a.search(h_ch, var, S, 'C', a.RES)
            mode = 'C'
        else:
            W = a.ar.beams(h_ch, var, p[None], True)
            R = a.ar.rates(S, W, a.RES)
            cap = np.partition(R, 2, axis=0)[2]
            mode = 'M' if j > 31 else 'P'
            if variant == 'switch':
                assert mode == 'P', 'Switch attempted Mixed mode!'
            if variant == 'sdma':
                assert mode == 'P', 'SDMA attempted non-Private mode!'
        act = select_variant(g, state, pol, [(mode, ids, cap[0], 0)], variant)
        if act or not ids or not allow_common_fallback:
            return act, (W[0] if act is not None else None), back, (mode if act is not None else 'NONE')
        ids = []
    return None, None, 1, 'NONE'


def build_train_groups(model_frozen, model_4out, variant):
    with (h.ROOT / 'tmp_2b_groups').open('rb') as f:
        gs_cached = pickle.load(f)
    assert len(gs_cached) == 35 and {g[0]['sc'] for g in gs_cached} == set(h.TRAIN)
    if variant != 'full_lvl4':
        for g in gs_cached:
            a.encode(model_frozen, g)
        return gs_cached
    # Reload exact same 7 train scenes / 35 snapshots with level-4 bytes included
    from .joint_screen import load as snapshots
    from .evaluate import codec
    from .audit_motion import motion
    ids = sorted(h.TRAIN)
    frs = sorted({int(g[0]['fr']) for g in gs_cached})
    raw = snapshots([('train', i) for i in ids], codec)
    gs = [[s for s in raw if s['sc'] == i and s['fr'] == t] for i in ids for t in frs]
    assert {(int(g[0]['sc']), int(g[0]['fr'])) for g in gs} == {(int(g[0]['sc']), int(g[0]['fr'])) for g in gs_cached}
    meta = motion(gs)
    for g in gs:
        for s in g:
            for k, o in s['o'].items():
                o['motion'] = meta[f"{s['sc']}/{s['fr']}/{s['car']}/{k}"]
                if o['motion'][1] is None:
                    o['motion'][1] = [0., 0.]
                assert len(o['c']) == 5 and 4 in o['bytes'], f'missing lvl4 on train obj {k}'
        set_lvl4_semantics(g, model_frozen, model_4out)
    return gs


def generate_teacher(gs, variant, pol, allowed_modes):
    t0 = time.perf_counter()
    rows = []
    mode_counts = collections.Counter()
    for draw in range(6):
        for g in gs:
            state = a.empty(g)
            led = {}
            for t, (H, G, post) in enumerate(draws(g, draw)):
                x = observe_lvl4(g, state, H, t) if variant == 'full_lvl4' else h.observe(g, state, H, t)
                if x is None:
                    continue
                cand, W = a.fast(g, H, post, t, pol, legacy8=False)
                act = select_variant(g, state, pol, cand, variant)
                if not act:
                    continue
                w = W[act[2]]
                p = (abs(w) ** 2).sum(0) / a.PT
                ids = np.flatnonzero(p[1:] > 0)
                j = sum(1 << int(k) for k in ids) + (31 if len(ids) and p[0] > 0 else 0)
                mm = int(h.MT[j].item())
                assert mm in allowed_modes, f'{variant} teacher leaked disallowed mode {mm}'
                z = np.zeros(6, np.float32)
                if j > 31:
                    z[0] = np.log(p[0] / p[1:].sum())
                if len(ids):
                    v = np.log(p[1 + ids])
                    z[1 + ids] = v - v.mean()
                assert all(x[k, 1] > 0 for k in ids) and np.allclose(power(j, z, len(g))[0], p, atol=1e-7)
                rows.append((x, j, z))
                mode_counts[mm] += 1
                state, led, _ = a.apply(state, led, act, pol, w, G, t)
    X, J, Z = zip(*rows)
    demo = (torch.stack(X), torch.tensor(J), torch.from_numpy(np.stack(Z)))
    elapsed = time.perf_counter() - t0
    print(f'[{variant}] teacher n={len(J)}, modes={dict(mode_counts)}, time={elapsed:.1f}s', flush=True)
    torch.save(demo, OUT / f'demo_{variant}.pt')
    return demo, dict(n=len(J), modes={str(k): int(v) for k, v in mode_counts.items()}, sec=elapsed)


def train_bc(demo, variant, allowed_modes, seed=0):
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    net = h.Policy()
    X, J, Z = demo
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    logits = {}
    def save(name):
        def hook(module, args, out):
            logits[name] = out
        return hook
    handles = [getattr(net, k).register_forward_hook(save(k)) for k in ('mode', 'group')]
    mode_mask = torch.full((3,), -1e9, dtype=torch.float32)
    for mm in allowed_modes:
        mode_mask[mm] = 0.0
    for epoch in range(50):
        for ix in torch.randperm(len(J)).split(128):
            x, j, z = X[ix], J[ix], Z[ix]
            _, mu, _, _ = forward_masked(net, x, allowed_modes, j=j, greedy=True)
            lg = logits['group'].squeeze(2).masked_fill((x[:, :, 1] <= 0).float() @ h.U.T > 0, -1e9)
            lm_m = logits['mode'] + mode_mask[None, :]
            mode_loss = F.cross_entropy(lm_m, h.MT[j].long()) if len(allowed_modes) > 1 else torch.tensor(0.0)
            subset = (F.cross_entropy(lg, (j - 1) % 31, reduction='none') * (j != 0)).mean()
            reg = (F.smooth_l1_loss(mu, z, reduction='none') * mask(j)).sum() / len(j)
            loss = mode_loss + subset + 0.35 * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
    for handle in handles:
        handle.remove()
    elapsed = time.perf_counter() - t0
    torch.save(net.state_dict(), OUT / f'bc_{variant}_s{seed}.pt')
    print(f'[{variant}] BC s{seed} done in {elapsed:.1f}s', flush=True)
    return net, elapsed


def train_paired_ppo(bc_net, gs, variant, pol, allowed_modes, seed=0):
    """Exact watch12.py paired PPO recipe adapted to allowed_modes & variant."""
    t0 = time.perf_counter()
    allow_common_fallback = (0 in allowed_modes)
    net = copy.deepcopy(bc_net).train()
    torch.manual_seed(seed)
    opt = torch.optim.Adam([p for k, p in net.named_parameters() if not k.startswith('critic.')], lr=0.0001)
    tabs = [ref_full_lvl4(g) if variant == 'full_lvl4' else reference(g) for g in gs]
    rng = np.random.default_rng(945)
    hist = []
    seen_modes = collections.Counter()

    def util_fn(tab, st0):
        return utility_lvl4(tab, st0) if variant == 'full_lvl4' else utility(tab, st0)

    def obs_fn(g, st, H, t):
        return observe_lvl4(g, st, H, t) if variant == 'full_lvl4' else h.observe(g, st, H, t)

    def rollout_local(g, tab, slots):
        pair = (a.empty(g), {})
        samples = []; r = []; ref = []
        def step(pr, t, greedy):
            state, led = pr
            H, G, post = slots[t]
            x = obs_fn(g, state, H, t)
            if x is not None:
                j, z, lp, _ = forward_masked(net, x[None], allowed_modes, greedy=greedy)
                j_i = int(j.item())
                assert int(h.MT[j_i].item()) in allowed_modes
                act, beam, _, mode_used = decide_variant(g, state, H, post, t, j_i, z[0].numpy(), variant, pol, allow_common_fallback)
                if not greedy:
                    seen_modes[mode_used] += 1
                    samples.append((x, j, z, lp, t))
                state, led, _ = a.apply(state, led, act, pol, beam, G, t)
            return (state, led), 10 * util_fn(tab, state[0])

        for t in range(len(slots)):
            with torch.random.fork_rng(devices=[]):
                q_pr = copy.deepcopy(pair)
                s = []
                for u in range(t, len(slots)):
                    q_pr, v = step(q_pr, u, True)
                    s.append(v)
                ref.append(np.cumsum(s[::-1])[-1])
            pair, v = step(pair, t, False)
            r.append(v)
        y = np.cumsum(r[::-1])[::-1]
        return samples, y, ref

    for epoch in range(24):
        buf = []; scores = []
        for i in rng.permutation(len(gs))[:24]:
            g = gs[i]
            slots = list(draws(g, epoch + 10))
            with torch.no_grad():
                samples, ret, ref = rollout_local(g, tabs[i], slots)
            scores.append([ret[0], ref[0]])
            buf.extend((x, j, z, l, ret[t] - ref[t]) for x, j, z, l, t in samples)
        if not buf:
            continue
        x, j, z, l, y = zip(*buf)
        X, J, Z, L = torch.stack(x), torch.cat(j), torch.cat(z), torch.cat(l)
        adv = torch.tensor(y, dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for step_i in range(4):
            _, _, lp, _ = forward_masked(net, X, allowed_modes, j=J, z=Z)
            if not step_i:
                assert torch.allclose(lp, L, atol=1e-5)
            ratio = (lp - L).exp()
            loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            loss = loss - 0.01 * net.hm - 0.005 * net.hg - 0.001 * net.hz
            net.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        hist.append([epoch, (np.mean(scores, 0) * 2).tolist(), torch.bincount(h.MT[J].long(), minlength=3).tolist()])
    elapsed = time.perf_counter() - t0
    if variant == 'switch':
        assert seen_modes.get('M', 0) == 0, f'Switch leaked M: {seen_modes}'
    if variant == 'sdma':
        assert seen_modes.get('C', 0) == 0 and seen_modes.get('M', 0) == 0, f'SDMA leaked C/M: {seen_modes}'
    torch.save(net.state_dict(), OUT / f'pair_{variant}_s{seed}.pt')
    (OUT / f'train_{variant}_s{seed}.json').write_text(json.dumps(hist), encoding='utf-8')
    print(f'[{variant}] PPO s{seed} done in {elapsed:.1f}s, sampled_modes={dict(seen_modes)}, last={hist[-1]}', flush=True)
    return net.eval(), dict(sec=elapsed, sampled_modes=dict(seen_modes))


@torch.inference_mode()
def eval_on_dev(dev_gs, model_frozen, model_4out, net, variant, pol, allowed_modes, K=5, do_refine=True, reconcile_frozen=None):
    """Evaluate one arm on all 105 dev snapshots (seed 0) with full metrics & strict assertions."""
    include_common = (0 in allowed_modes)
    req_ok = req_tot = 0
    u_all = []; g_all = []; n_all = []; ms_active = []
    mode_cnt = collections.Counter()
    dual_tx = dual_rx = common_tx = 0
    ref_trig = ref_chg = 0
    cand_counts = []
    max_du = 0.0
    bit_mismatch = 0

    for g in dev_gs:
        sc_id = int(g[0]['sc']); fr_id = int(g[0]['fr']); n_veh = len(g)
        slots = a.slots(g)
        if variant == 'full_lvl4':
            set_lvl4_semantics(g, model_frozen, model_4out)
            tab = ref_full_lvl4(g)
        else:
            f2.encode(model_frozen, g)
            tab = reference(g)
        st = a.empty(g)
        led = {}
        for t, (H, G, post) in enumerate(slots):
            t0 = q.clock()
            active = any(
                o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
                for s, d in zip(g, st[0])
                for k, o in s['o'].items()
                for j in ((4,) if variant == 'full_lvl4' else (1, 2))
                if j > d.get(k, 0)
            )
            act = w = None
            is_obs = False
            chg_i = 0
            if active:
                h_ch, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
                x = observe_lvl4(g, st, H, t) if variant == 'full_lvl4' else q.obs_fn(g, st, H, t)
                if x is not None:
                    is_obs = True
                    cs = []; ws = []; ps = []
                    if include_common:
                        c_com, w_com = q.eval_common_cand(h_ch, var, S)
                        cs.append(c_com); ws.append(w_com); ps.append(None)
                    tk = learned_topk_masked(net, x[None], K, allowed_modes)
                    props = [(*power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in tk]
                    if props:
                        beams = a.ar.beams(h_ch, var, np.stack([r[0] for r in props]), True)
                        caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
                        for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
                            if variant in ('switch', 'sdma'):
                                assert m == 'P'
                            cs.append((m, ids, cap, len(ws)))
                            ws.append(wi)
                            ps.append(p)
                    cand_counts.append(len(cs))
                    act = select_variant(g, st, pol, cs, variant) if cs else None
                    if act:
                        ix = act[2]; w = ws[ix]
                        if do_refine and act[3][-1] == 'M':
                            assert variant not in ('switch', 'sdma')
                            ref_trig += 1
                            act, w, chg_i = q.refine(g, st, h_ch, var, S, ps[ix], cs[ix][1], act, w)
                            ref_chg += int(chg_i)
                elif include_common:
                    c_com, w_com = q.eval_common_cand(h_ch, var, S)
                    act = select_variant(g, st, pol, [c_com], variant)
                    if act:
                        w = w_com
            ms = (q.clock() - t0) / 1e6
            if is_obs:
                ms_active.append(ms)
            st, led, r = a.apply(st, led, act, pol, w, G, t)
            mode_cnt[act[3][-1] if act else 'IDLE'] += 1
            sc_b, sp_b = r.get('sent_c', 0), r.get('sent_p', 0)
            rc_b, rp_b = r.get('rx_c', 0), r.get('rx_p', 0)
            if sc_b > 0:
                common_tx += 1
            if min(sc_b, sp_b) > 0:
                dual_tx += 1
            if min(rc_b, rp_b) > 0:
                dual_rx += 1
            u_slot = 100.0 * (utility_lvl4(tab, st[0]) if variant == 'full_lvl4' else utility(tab, st[0]))
            scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
            u_all.append(u_slot)
            g_all.append(100.0 * float(np.mean([u for u, _ in scores])))
            nv = [v for _, v in scores if v is not None]
            if nv:
                n_all.append(100.0 * float(np.mean(nv)))
            if reconcile_frozen is not None:
                fr = reconcile_frozen[(sc_id, fr_id, 0, 1, t)]
                du = abs(u_slot - fr[5])
                if du > max_du:
                    max_du = du
                if (du >= 1e-10 or int(chg_i) != int(fr[9])
                        or int(sc_b) != int(fr[10]) or int(sp_b) != int(fr[11])
                        or int(r.get('eff_c', 0)) != int(fr[12]) or int(r.get('eff_p', 0)) != int(fr[13])
                        or int(rc_b) != int(fr[14]) or int(rp_b) != int(fr[15])):
                    bit_mismatch += 1
                    raise AssertionError(f'Reconciliation failed at ({sc_id},{fr_id},t={t}): du={du}, bits=({sc_b},{sp_b}) vs {fr[10:12]}')

        # 5-slot critical semantic delivery rate (exact 3-30m & CPA<=15m definition as qos_screen.requests)
        if variant == 'full_lvl4':
            for u_i, s_i in enumerate(g):
                for k_i, o_i in s_i['o'].items():
                    d_v, v_v = np.asarray(o_i['motion'], dtype=float)
                    dist_i = float(np.linalg.norm(d_v))
                    tcpa_i = float(np.clip(-d_v.dot(v_v) / max(float(v_v.dot(v_v)), 1e-9), 0, 2))
                    gap_i = float(np.linalg.norm(d_v + tcpa_i * v_v))
                    if 3 <= dist_i <= 30 and gap_i <= 15:
                        req_tot += 1
                        if st[0][u_i].get(k_i, 0) >= 1:
                            req_ok += 1
        else:
            reqs, _ = qs.requests(g)
            for r_item in reqs:
                req_tot += 1
                if st[0][r_item['car']].get(r_item['obj'], 0) >= 1:
                    req_ok += 1

    if variant == 'switch':
        assert dual_tx == 0 and mode_cnt.get('M', 0) == 0 and ref_trig == 0, f'Switch violation: dual_tx={dual_tx}, M={mode_cnt}'
    if variant == 'sdma':
        assert common_tx == 0 and mode_cnt.get('C', 0) == 0 and mode_cnt.get('M', 0) == 0 and ref_trig == 0, f'SDMA violation: common_tx={common_tx}, modes={mode_cnt}'

    return dict(
        u100=float(np.mean(u_all)),
        glob_iou=float(np.mean(g_all)),
        near_iou=float(np.mean(n_all)),
        req_ok=int(req_ok),
        req_tot=int(req_tot),
        req_pct=float(100.0 * req_ok / max(req_tot, 1)),
        p50_ms=float(np.percentile(ms_active, 50)) if ms_active else 0.0,
        p95_ms=float(np.percentile(ms_active, 95)) if ms_active else 0.0,
        dual_tx=int(dual_tx),
        dual_rx=int(dual_rx),
        common_tx=int(common_tx),
        modes={k: int(v) for k, v in mode_cnt.items()},
        mean_cands=float(np.mean(cand_counts)) if cand_counts else 0.0,
        min_cands=int(min(cand_counts)) if cand_counts else 0,
        max_cands=int(max(cand_counts)) if cand_counts else 0,
        ref_trig=int(ref_trig),
        ref_chg=int(ref_chg),
        reconcile_max_du=float(max_du) if reconcile_frozen is not None else None,
        reconcile_bit_mismatches=int(bit_mismatch) if reconcile_frozen is not None else None,
    )


def run():
    pt_now = float(a.ar.phy.PT)
    n_now = float(a.ar.N)
    print(f'RUNTIME PHYSICS: PT={pt_now!r}, N={n_now!r}', flush=True)
    assert abs(pt_now - EXPECTED_PT) < 1e-18 and abs(n_now - EXPECTED_NOISE) < 1e-28

    OUT.mkdir(parents=True, exist_ok=True)
    model_frozen, dev_gs = dv.dev()
    dev_gs_raw = copy.deepcopy(dev_gs)
    model_4out = fit_level4_predictor()
    manifest = dv.read(dv.D / 'manifest.json')
    frozen_p2 = dv.read(dv.D / 'rows.json')['pair_v2_K5r']
    frozen_map = {(int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4])): r for r in frozen_p2}

    # Load frozen pair_v2 seed 0
    full_net = None
    for kind, i, path in dv.paths():
        if kind == 'pair_v2' and i == 0:
            rel = path.relative_to(a.OUT).as_posix()
            assert dv.digest(path) == manifest['weights'][rel]
            full_net = dv.network(path)
    assert full_net is not None

    results = {}
    costs = {}

    # 1. Reference reconciliation: Full frozen pair_v2_K5r seed 0
    print('\n=== Reconciling Full (frozen pair_v2_K5r seed 0) ===', flush=True)
    results['full_frozen_s0'] = eval_on_dev(dev_gs, model_frozen, model_4out, full_net, 'full_nofb', 'CPM', (0, 1, 2), K=5, do_refine=True, reconcile_frozen=frozen_map)
    print(f"RECONCILED Full s0: U={results['full_frozen_s0']['u100']:.4f}, max_dU={results['full_frozen_s0']['reconcile_max_du']:.3e}", flush=True)

    # 2. Stage 0: Zero-retrain component removal precheck (Switch & SDMA)
    print('\n=== Stage 0: Zero-retrain precheck (DEV, seed 0) ===', flush=True)
    results['switch_frozen_mask_s0'] = eval_on_dev(dev_gs, model_frozen, model_4out, full_net, 'switch', 'CP', (0, 1), K=5, do_refine=False)
    results['sdma_frozen_mask_s0'] = eval_on_dev(dev_gs, model_frozen, model_4out, full_net, 'sdma', 'P', (1,), K=5, do_refine=False)
    print(f"Stage0 Switch: U={results['switch_frozen_mask_s0']['u100']:.4f}, dual_tx={results['switch_frozen_mask_s0']['dual_tx']}", flush=True)
    print(f"Stage0 SDMA:   U={results['sdma_frozen_mask_s0']['u100']:.4f}, common_tx={results['sdma_frozen_mask_s0']['common_tx']}, mean_cands={results['sdma_frozen_mask_s0']['mean_cands']:.2f}", flush=True)

    # 3. Stage 1: Seed-0 independent BC + paired PPO training for all 3 ablations
    specs = (
        ('full_lvl4', 'CPM', (0, 1, 2), True),
        ('switch', 'CP', (0, 1), False),
        ('sdma', 'P', (1,), False),
    )
    for variant, pol, allowed, do_ref in specs:
        print(f'\n=== Stage 1: Independent seed-0 training for {variant} ===', flush=True)
        gs_tr = build_train_groups(model_frozen, model_4out, variant)
        demo_path = OUT / f'demo_{variant}.pt'
        if demo_path.exists():
            demo = torch.load(demo_path, weights_only=True)
            mc = collections.Counter(int(h.MT[j].item()) for j in demo[1])
            t_info = dict(n=len(demo[1]), modes={str(k): int(v) for k, v in mc.items()}, sec=0.0, cached=True)
            print(f'[{variant}] loaded cached teacher n={len(demo[1])}, modes={dict(mc)}', flush=True)
        else:
            demo, t_info = generate_teacher(gs_tr, variant, pol, allowed)
        bc_net, bc_sec = train_bc(demo, variant, allowed, seed=0)
        p_net, p_info = train_paired_ppo(bc_net, gs_tr, variant, pol, allowed, seed=0)
        costs[variant] = dict(teacher=t_info, bc_sec=bc_sec, ppo=p_info)
        res = eval_on_dev(dev_gs_raw if variant == 'full_lvl4' else dev_gs, model_frozen, model_4out, p_net, variant, pol, allowed, K=5, do_refine=do_ref)
        results[f'{variant}_retrain_s0'] = res
        print(f"Stage1 {variant}: U={res['u100']:.4f}, glob={res['glob_iou']:.3f}%, near={res['near_iou']:.3f}%, P50={res['p50_ms']:.2f}ms, dual_tx={res['dual_tx']}, common_tx={res['common_tx']}", flush=True)

    summary = dict(physics=dict(PT=pt_now, N=n_now), results=results, costs=costs)
    dv.save(OUT / 'summary.json', summary)

    # Write clean UTF-8 report
    labels = [
        ('full_frozen_s0', 'Full (冻结 `pair_v2_K5r` s0)'),
        ('switch_frozen_mask_s0', 'Switch 预检 (冻结权重屏蔽 `m=2`)'),
        ('sdma_frozen_mask_s0', 'SDMA 预检 (冻结权重屏蔽 `m=0,2`)'),
        ('full_lvl4_retrain_s0', '`Full-2D-zlib + RSMA` (独立训练 s0)'),
        ('switch_retrain_s0', '`NoFB-Rel + Switch` (独立训练 s0)'),
        ('sdma_retrain_s0', '`NoFB-Rel + SDMA` (独立训练 s0)'),
    ]
    lines = [
        '# 三模块联合消融第一阶段报告（Phase 1：零重训预检 + 单种子独立训练）',
        '',
        f'- 物理层断言通过：`PT = {pt_now!r}` W，`N = {n_now!r}` W（已启用 `dv.single()`）。',
        f"- 冻结参考线对账通过（`pair_v2_K5r` s0）：`max |Δdriving100| = {results['full_frozen_s0']['reconcile_max_du']:.3e}`，比特/动作差异 `{results['full_frozen_s0']['reconcile_bit_mismatches']}`。",
        '- 严格范围：仅使用 7 训练场景（35 快照）与 21 开发场景（105 快照），未触碰 37 个留出场景。',
        '- 注：本阶段为 **seed=0 流程与初步验证**，不作多场景显著性结论，也不自动扩展至六种子。',
        '',
        '## 1. 开发集单种子综合指标对比（105 快照，525 时隙）',
        '',
        '| 方案 | `U×100` | 全局 IoU | 近场 IoU | 关键交付 `s5%` | P50 / P95 (ms) | 双发 / 双收 | 平均候选(min–max) | `refine` 触/改 |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for key, label in labels:
        r = results[key]
        lines.append(
            f"| {label} | {r['u100']:.4f} | {r['glob_iou']:.3f}% | {r['near_iou']:.3f}% | "
            f"{r['req_pct']:.2f}% ({r['req_ok']}/{r['req_tot']}) | {r['p50_ms']:.2f} / {r['p95_ms']:.2f} | "
            f"{r['dual_tx']} / {r['dual_rx']} | {r['mean_cands']:.2f} ({r['min_cands']}–{r['max_cands']}) | "
            f"{r['ref_trig']} / {r['ref_chg']} |"
        )
    lines.extend([
        '',
        '## 2. 动作泄露检查与单种子训练耗时',
        '',
        '| 消融组 | 教师样本数 / 模式分布 | 教师耗时 | BC 耗时 | PPO 耗时 | PPO 采样模式 | 评估 `common_tx` / `dual_tx` |',
        '| :--- | :--- | :---: | :---: | :---: | :--- | :---: |',
    ])
    for variant, _, _, _ in specs:
        c = costs[variant]
        r = results[f'{variant}_retrain_s0']
        lines.append(
            f"| `{variant}` | `{c['teacher']['n']}` / `{c['teacher']['modes']}` | "
            f"{c['teacher']['sec']:.1f}s | {c['bc_sec']:.1f}s | {c['ppo']['sec']:.1f}s | "
            f"`{c['ppo']['sampled_modes']}` | `{r['common_tx']}` / `{r['dual_tx']}` |"
        )
    lines.append('')
    (OUT / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'\nSaved {OUT / "report.md"} and {OUT / "summary.json"}', flush=True)


if __name__ == '__main__':
    l, n, p = dv.single()
    with l, n, p:
        run()
