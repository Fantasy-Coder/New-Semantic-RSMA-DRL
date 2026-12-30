"""Zero-training DROO gate probe: Learned Top-K vs Heuristic Top-K vs Math Search.

Frozen models, frozen physics, frozen NoFB-Rel, frozen driving_objective.
Strictly 21 dev scenes (105 snapshots). Never touches the 37 holdout scenes.
"""
import collections, json, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import t as student
from threadpoolctl import threadpool_limits

from . import step2a as a, bc_hppo as b, paired_ppo as pp
from .driving_objective import reference, utility
from .hppo_gae import Policy, MT, UT, U, observe, TRAIN
from .step2b import power

OUT = a.OUT / 'droo_gate'


def load_net(kind, seed):
    net = Policy()
    path = (pp.OUT if kind == 'pair' else b.OUT) / f'{kind}{seed}.pt'
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval()


def eval_common_cand(h, var, S):
    desc, cap, W = a.search(h, var, S, 'C', a.RES)
    return ('C', [], cap[0], 0), W[0]


def eval_pm_cand(h, var, S, p, ids, mode):
    W = a.ar.beams(h, var, p[None], True)
    R = a.ar.rates(S, W, a.RES)
    cap = np.partition(R, 2, axis=0)[2]
    return (mode, ids, cap[0], 0), W[0]


@torch.no_grad()
def learned_topk(net, x, K):
    """Return top-(K-1) non-Common (j, z) by exact 3-level log-probability."""
    f = net.enc(x[:, :, :12]) * x[:, :, :1]
    n = x[:, :, 0].sum(1, keepdim=True)
    pooled = f.sum(1) / n
    active = x[:, :, 1] > 0
    valid = active[:, :, None] & active[:, None, :] & ~torch.eye(5, dtype=torch.bool)[None]
    compat = (1 - x[:, :, 12:]) * valid
    ctx = torch.cat([
        n / 5,
        active.float().mean(1, keepdim=True),
        compat.amax((1, 2))[:, None],
        (compat.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1))[:, None],
    ], 1)
    lm = net.mode(torch.cat([pooled, ctx], 1))
    lmp = lm.log_softmax(1)[0]
    count = U.sum(1)
    groups = (U @ f) / count[:, None]
    corr = x[:, :, 12:]
    pair = ((U @ corr) * U).sum(2) / (count * (count - 1)).clamp_min(1)
    extra = torch.stack([count.expand_as(pair) / 5, pair], 2)
    bad = (x[:, :, 1] <= 0).float() @ U.T > 0  # (1, 31)

    cands = []
    for m_idx in (1, 2):
        mode_oh = F.one_hot(torch.tensor([m_idx]), 3).float()
        lg = net.group(torch.cat([groups, mode_oh[:, None].expand(-1, 31, -1), extra], 2)).squeeze(2)
        lg = lg.masked_fill(bad, -1e9)
        lgp = lg.log_softmax(1)[0]
        valid_q = torch.nonzero(~bad[0], as_tuple=False).flatten().tolist()
        for q in valid_q:
            score = float((lmp[m_idx] + lgp[q]).item())
            j = 1 + q + (31 if m_idx == 2 else 0)
            cands.append((score, j, m_idx, q))
    cands.sort(key=lambda z: -z[0])
    chosen = cands[:max(K - 1, 0)]
    out = []
    for _, j, m_idx, q in chosen:
        mode_oh = F.one_hot(torch.tensor([m_idx]), 3).float()
        cc = torch.cat([groups[0:1, q], mode_oh], 1)
        alpha = net.alpha(torch.cat([pooled, cc, extra[0:1, q]], 1))
        link = (corr @ UT[j, :, None]) / count[q, None, None]
        v = net.private(torch.cat([f, cc[:, None].expand(-1, 5, -1), link], 2)).squeeze(2)
        mu = torch.cat([alpha, v], 1)[0].numpy()
        out.append((j, mu))
    return out


def heuristic_topk(g, state, H, K):
    """Online-only heuristic: score non-empty subsets by unique semantic value * spatial compat."""
    n = len(g)
    sets = []
    obj_val = []
    for i, s in enumerate(g):
        d = state[0][i]
        keys = {}
        for k, o in s['o'].items():
            old = d.get(k, 0)
            if old >= 2 or o['rel'] <= 0:
                continue
            y = o['base']
            b = (y[1] - y[old]) * o['rel'] if old == 0 else 0.0
            z = (y[2] - y[old]) * o['rel']
            v = max(b, z)
            if v > 0:
                keys[k] = v
        sets.append(set(keys))
        obj_val.append(keys)
    active = [i for i in range(n) if sets[i]]
    if not active:
        return []
    seen = collections.Counter(k for ks in sets for k in ks)
    uniq = [sum(v / seen[k] for k, v in obj_val[i].items()) for i in range(n)]
    norms = np.linalg.norm(H, axis=1, keepdims=True)
    hn = H / np.maximum(norms, 1e-12)
    corr = np.abs(hn @ hn.conj().T)

    scored = []
    for mask in range(1, 1 << n):
        ids = [i for i in range(n) if (mask >> i) & 1]
        if any(i not in active for i in ids):
            continue
        if len(ids) == 1:
            comp = 1.0
        else:
            pairs = [1.0 - corr[i, j] for idx, i in enumerate(ids) for j in ids[idx + 1:]]
            comp = float(np.mean(pairs))
        score = sum(uniq[i] for i in ids) * (0.5 + 0.5 * comp)
        scored.append((score, ids))
    scored.sort(key=lambda z: -z[0])
    out = []
    for _, ids in scored[:max(K - 1, 0)]:
        p = np.zeros(n + 1)
        p[0] = 0.75
        p[np.add(ids, 1)] = 0.25 / len(ids)
        out.append((p, ids, 'M'))
    return out


def eval_episode(g, slot_draws, model, mode_name, net=None, K=1):
    state = a.empty(g)
    ledger = {}
    table = None
    rows = []
    for t, (H, G, post) in enumerate(slot_draws):
        start = time.perf_counter_ns()
        if t == 0:
            a.encode(model, g)
        active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, state[0])
            for k, o in s['o'].items()
            for j in (1, 2) if j > d.get(k, 0)
        )
        act = beam = None
        mode = 'idle'
        if active:
            h, var, S = post(g, H, .02, np.random.default_rng(a.seed(g, t)))
            if mode_name == 'Common':
                c0, w0 = eval_common_cand(h, var, S)
                act = a.select(g, state, 'CPM', [c0])
                beam = w0
                mode = 'C' if act else 'idle'
            elif mode_name == 'RSMA':
                cand, W = a.fast(g, H, post, t, 'CPM', legacy8=False)
                act = a.select(g, state, 'CPM', cand)
                if act:
                    beam = W[act[2]].copy()
                    mode = act[3][-1]
            elif mode_name == 'heur':
                cands = []
                ws = []
                c0, w0 = eval_common_cand(h, var, S)
                cands.append(c0); ws.append(w0)
                for p_vec, ids, mm in heuristic_topk(g, state, H, K):
                    ci, wi = eval_pm_cand(h, var, S, p_vec, ids, mm)
                    cands.append((ci[0], ci[1], ci[2], len(ws)))
                    ws.append(wi)
                act = a.select(g, state, 'CPM', cands)
                if act:
                    beam = ws[act[2]]
                    mode = act[3][-1]
            elif mode_name in ('bc', 'pair'):
                x = observe(g, state, H, t)
                if K == 1:
                    with torch.no_grad():
                        j, mu, _, _ = net(x[None], greedy=True)
                    jj = int(j.item()); z = mu[0].detach().numpy()
                    p_vec, ids = power(jj, z, len(g))
                    if not ids:
                        c0, w0 = eval_common_cand(h, var, S)
                        act = a.select(g, state, 'CPM', [c0])
                        beam = w0; mode = 'C' if act else 'idle'
                    else:
                        mm = 'M' if jj > 31 else 'P'
                        ci, wi = eval_pm_cand(h, var, S, p_vec, ids, mm)
                        act = a.select(g, state, 'CPM', [ci])
                        if act:
                            beam = wi; mode = mm
                        else:
                            c0, w0 = eval_common_cand(h, var, S)
                            act = a.select(g, state, 'CPM', [c0])
                            beam = w0; mode = 'C' if act else 'idle'
                else:
                    cands = []; ws = []
                    c0, w0 = eval_common_cand(h, var, S)
                    cands.append(c0); ws.append(w0)
                    for jj, z in learned_topk(net, x[None], K):
                        p_vec, ids = power(jj, z, len(g))
                        if not ids:
                            continue
                        mm = 'M' if jj > 31 else 'P'
                        ci, wi = eval_pm_cand(h, var, S, p_vec, ids, mm)
                        cands.append((ci[0], ci[1], ci[2], len(ws)))
                        ws.append(wi)
                    act = a.select(g, state, 'CPM', cands)
                    if act:
                        beam = ws[act[2]]
                        mode = act[3][-1]
            else:
                raise ValueError(mode_name)
        a.wire(g, act)
        end = time.perf_counter_ns()
        state, ledger, st = a.apply(state, ledger, act, 'CPM', beam, G, t)
        if table is None:
            table = reference(g)
        pairs = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, state[0])]
        y = float(np.mean([q[0] for q in pairs]))
        near = [q[1] for q in pairs if q[1] is not None]
        rows.append(dict(
            sc=g[0]['sc'], fr=g[0]['fr'], n=len(g), slot=t + 1,
            active=int(active), tx=int(bool(act)), mode=mode,
            ms=(end - start) / 1e6,
            driving=float(utility(table, state[0])),
            iou=y, near=float(np.mean(near)) if near else None,
            sent_c=st.get('sent_c', 0), sent_p=st.get('sent_p', 0),
            eff_c=st.get('eff_c', 0), eff_p=st.get('eff_p', 0),
        ))
    return rows


def summarize_rows(rows):
    driving = 100 * np.mean([r['driving'] for r in rows])
    iou = 100 * np.mean([r['iou'] for r in rows])
    near = 100 * np.mean([r['near'] for r in rows if r['near'] is not None])
    mixed = sum(r['mode'] == 'M' for r in rows)
    dual_tx = sum(r['sent_c'] > 0 and r['sent_p'] > 0 for r in rows)
    eff_c = sum(r['eff_c'] for r in rows)
    eff_p = sum(r['eff_p'] for r in rows)
    p_share = 100 * eff_p / max(eff_c + eff_p, 1)
    act_ms = [r['ms'] for r in rows if r['active']]
    p50, p95 = np.percentile(act_ms, [50, 95]).tolist()
    by_n = {}
    for n in sorted({r['n'] for r in rows}):
        ms_n = [r['ms'] for r in rows if r['active'] and r['n'] == n]
        if ms_n:
            by_n[str(n)] = np.percentile(ms_n, [50, 95]).round(3).tolist()
    return dict(
        driving=float(driving), iou=float(iou), near=float(near),
        mixed=int(mixed), dual_tx=int(dual_tx), eff_p_share=float(p_share),
        p50=float(p50), p95=float(p95), by_n=by_n,
    )


def paired_ci(sc_a, sc_b):
    d = sc_a - sc_b
    m = float(d.mean())
    h = float(student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return dict(mean=m, lo=m - h, hi=m + h, wins=int((d > 0).sum()), n=len(d))


def scene_vec(rows):
    scenes = sorted({r['sc'] for r in rows})
    return np.array([100 * np.mean([r['driving'] for r in rows if r['sc'] == s]) for s in scenes])


def run():
    OUT.mkdir(exist_ok=True)
    model, gs = a.data()
    assert not (set(TRAIN) & {g[0]['sc'] for g in gs}) and len(gs) == 105
    cases = [(g, a.slots(g)) for g in gs]

    # Warm-up by car count
    bc0 = load_net('bc', 0)
    for n in sorted({len(g) for g in gs}):
        g, d = next(x for x in cases if len(x[0]) == n)
        eval_episode(g, d, model, 'Common')
        eval_episode(g, d, model, 'heur', K=3)
        eval_episode(g, d, model, 'bc', net=bc0, K=3)

    configs = [
        ('Common', 'Common', None, 1),
        ('RSMA', 'RSMA', None, 1),
        ('heur_K3', 'heur', None, 3),
        ('heur_K5', 'heur', None, 5),
    ]
    for kind in ('bc', 'pair'):
        for K in (1, 3, 5):
            for seed in range(3):
                configs.append((f'{kind}_K{K}_s{seed}', kind, load_net(kind, seed), K))

    raw = {}
    for label, mode_name, net, K in configs:
        t0 = time.perf_counter()
        rows = []
        for g, d in cases:
            rows.extend(eval_episode(g, d, model, mode_name, net=net, K=K))
        raw[label] = rows
        s = summarize_rows(rows)
        print(f"{label:12s} | drv={s['driving']:.4f} | iou={s['iou']:.3f}% | near={s['near']:.3f}% "
              f"| dual={s['dual_tx']:3d} | p%={s['eff_p_share']:5.2f}% | P50/95={s['p50']:.2f}/{s['p95']:.2f}ms "
              f"| ({time.perf_counter()-t0:.1f}s)", flush=True)

    c_drv = summarize_rows(raw['Common'])['driving']
    r_drv = summarize_rows(raw['RSMA'])['driving']
    gap = r_drv - c_drv

    summary = {'Common': summarize_rows(raw['Common']), 'RSMA': summarize_rows(raw['RSMA'])}
    sc_map = {'Common': scene_vec(raw['Common']), 'RSMA': scene_vec(raw['RSMA'])}
    for K in (3, 5):
        lbl = f'heur_K{K}'
        summary[lbl] = summarize_rows(raw[lbl])
        summary[lbl]['recov_pct'] = 100 * (summary[lbl]['driving'] - c_drv) / gap
        sc_map[lbl] = scene_vec(raw[lbl])

    for kind in ('bc', 'pair'):
        for K in (1, 3, 5):
            lbl = f'{kind}_K{K}'
            ss = [summarize_rows(raw[f'{lbl}_s{i}']) for i in range(3)]
            avg = {
                k: float(np.mean([x[k] for x in ss]))
                for k in ('driving', 'iou', 'near', 'mixed', 'dual_tx', 'eff_p_share', 'p50', 'p95')
            }
            by_n = {}
            for n in ss[0]['by_n']:
                by_n[n] = np.mean([x['by_n'][n] for x in ss], axis=0).round(3).tolist()
            avg['by_n'] = by_n
            avg['recov_pct'] = 100 * (avg['driving'] - c_drv) / gap
            avg['seeds'] = ss
            summary[lbl] = avg
            sc_map[lbl] = np.mean([scene_vec(raw[f'{lbl}_s{i}']) for i in range(3)], axis=0)

    diffs = {}
    for K in (3, 5):
        for kind in ('bc', 'pair'):
            diffs[f'{kind}_K{K}-heur_K{K}'] = paired_ci(sc_map[f'{kind}_K{K}'], sc_map[f'heur_K{K}'])
            diffs[f'{kind}_K{K}-{kind}_K1'] = paired_ci(sc_map[f'{kind}_K{K}'], sc_map[f'{kind}_K1'])
        diffs[f'heur_K{K}-Common'] = paired_ci(sc_map[f'heur_K{K}'], sc_map['Common'])

    out = {'summary': summary, 'diffs': diffs, 'gap_rsma_common': float(gap)}
    (OUT / 'summary.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('\n=== PAIRED SCENE-LEVEL 95% CI ===')
    for k, v in diffs.items():
        print(f"{k:22s}: {v['mean']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]  wins={v['wins']}/{v['n']}")
    print('\n=== RECOV % OF (RSMA - COMMON) & CAR-COUNT P50 ms ===')
    for k in ('Common', 'heur_K3', 'heur_K5', 'bc_K1', 'bc_K3', 'bc_K5', 'pair_K1', 'pair_K3', 'pair_K5', 'RSMA'):
        s = summary[k]
        rec = s.get('recov_pct', 0.0 if k == 'Common' else 100.0)
        print(f"{k:10s} | drv={s['driving']:.4f} | recov={rec:5.1f}% | P50/95={s['p50']:.2f}/{s['p95']:.2f}ms | by_n={s['by_n']}")


if __name__ == '__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1), patch.object(a.ar, 'N', a.NOISE), patch.object(a.ar.phy, 'PT', a.PT):
        run()
