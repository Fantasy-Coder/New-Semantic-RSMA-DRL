"""Zero-retrain apples-to-apples comparison: old SAC v2 vs new SAC masked, BOTH under mask_and_renorm.

Scope:
  - 21 dev scenes frame 50, 3 seeds each (315 active slots per method)
  - Zero retraining, zero edits to frozen modules, zero holdout37 access.
  - Compares per-scene U*100 diff (95% paired t CI, W/T/L), per-seed metrics,
    raw-vs-repaired action breakdown, and where retraining actually helped or hurt.

Run: python -B -m downlink.sac_v2_vs_masked_dev
"""
from collections import Counter
import json
import numpy as np
import torch
from scipy.stats import t as student

from .dev6 import single
from .sac_aligned import Actor, OUT as ALIGNED_OUT, encode_obs_np, inputs, obs_fn
from .sac_idle_fix_dev import action_to_power_masked, classify_unsent, execute_repaired
from .sac_masked_s3 import OUT as MASKED_OUT
from .qos_lexico_dev import a, eval_common_cand, eval_pm_cand, reference, utility

OUT = a.OUT / 'sac_v2_vs_masked'


@torch.inference_mode()
def trace_method(name, ckpt_dir, ckpt_fmt, groups, model):
    rows = []
    repairs = Counter()
    raw_modes = Counter()
    final_modes = Counter()
    per_seed = []
    for seed in range(3):
        net = Actor(hid=64)
        net.load_state_dict(torch.load(ckpt_dir / ckpt_fmt.format(seed), weights_only=True))
        net.eval()
        s_rows = []
        s_rep = Counter()
        s_ec = s_ep = s_dtx = s_drx = s_act = 0
        for g in groups:
            slots = a.slots(g)
            a.encode(model, g)
            tab = reference(g)
            st = a.empty(g)
            led = {}
            for t, (H, G, post) in enumerate(slots):
                active = any(
                    o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
                    for s, d in zip(g, st[0])
                    for k, o in s['o'].items()
                    for j in (1, 2)
                    if j > d.get(k, 0)
                )
                act = w = None
                if active:
                    s_act += 1
                    x = obs_fn(g, st, H, t)
                    o, m = encode_obs_np(x, len(g))
                    z, _ = net.sample(torch.from_numpy(o)[None], torch.from_numpy(m)[None], greedy=True)
                    h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
                    orders = a.ref.build_orders_v2(g, *st, (1, 2), 'nofb_rel')
                    valid_mask = [bool(orders[u + 1]) for u in range(len(g))]
                    p0, ids0, m0 = action_to_power_masked(z[0].numpy(), len(g), 'v2', valid_mask)
                    raw_modes[m0] += 1
                    c0, _ = eval_common_cand(h, var, S) if not ids0 else eval_pm_cand(h, var, S, p0, ids0, m0)
                    a0 = a.select(g, st, 'CPM', [c0])

                    act, w, cand = execute_repaired(g, st, h, var, S, z[0].numpy(), 'v2', 'mask_and_renorm')
                    m1 = cand[0] if act is not None else 'idle'
                    final_modes[m1] += 1
                    if a0 is None and act is not None:
                        tag = f'{m0}->{m1}'
                        repairs[tag] += 1
                        s_rep[tag] += 1
                st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
                ec = r.get('eff_c', 0)
                ep = r.get('eff_p', 0)
                s_ec += ec
                s_ep += ep
                if r.get('sent_c', 0) > 0 and r.get('sent_p', 0) > 0:
                    s_dtx += 1
                if r.get('rx_c', 0) > 0 and r.get('rx_p', 0) > 0:
                    s_drx += 1
                s_rows.append((g[0]['sc'], seed, t, 100.0 * utility(tab, st[0])))
        rows.extend(s_rows)
        per_seed.append(dict(
            seed=seed,
            u100=float(np.mean([r[3] for r in s_rows])),
            dual_tx_pct=100.0 * s_dtx / max(s_act, 1),
            dual_rx_pct=100.0 * s_drx / max(s_act, 1),
            priv_eff_pct=100.0 * s_ep / max(s_ec + s_ep, 1),
            repairs=dict(s_rep),
            repair_total=int(sum(s_rep.values())),
        ))
    return dict(
        name=name,
        u100=float(np.mean([r[3] for r in rows])),
        raw_modes=dict(raw_modes),
        final_modes=dict(final_modes),
        repairs=dict(repairs),
        repair_total=int(sum(repairs.values())),
        per_seed=per_seed,
        rows=rows,
    )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    _, groups, model = inputs()
    v2 = trace_method('v2_repaired', ALIGNED_OUT, 'v2_{}.pt', groups, model)
    mk = trace_method('masked_repaired', MASKED_OUT, 'sac_masked_{}.pt', groups, model)

    print('=== Same-Repair Comparison (mask_and_renorm, 21 dev scenes, 3 seeds) ===', flush=True)
    for res in (v2, mk):
        print(f"\n[{res['name']}] U={res['u100']:.4f} | repairs={res['repair_total']}/315 {res['repairs']}", flush=True)
        print(f"  raw_modes={res['raw_modes']} -> final_modes={res['final_modes']}", flush=True)
        for s in res['per_seed']:
            print(
                f"  seed={s['seed']} | U={s['u100']:.4f} | dTX={s['dual_tx_pct']:.1f}% dRX={s['dual_rx_pct']:.1f}% "
                f"| pEff={s['priv_eff_pct']:.2f}% | rep={s['repair_total']} {s['repairs']}",
                flush=True,
            )

    sc_diffs = []
    for g in groups:
        sc = g[0]['sc']
        u_v2 = float(np.mean([r[3] for r in v2['rows'] if r[0] == sc]))
        u_mk = float(np.mean([r[3] for r in mk['rows'] if r[0] == sc]))
        sc_diffs.append((sc, u_mk - u_v2, u_v2, u_mk))
    arr = np.array([d[1] for d in sc_diffs])
    n = len(arr)
    se = arr.std(ddof=1) / np.sqrt(n)
    half = float(student.ppf(0.975, n - 1) * se)
    mean_d = float(arr.mean())
    wins = int((arr > 1e-9).sum())
    ties = int((np.abs(arr) <= 1e-9).sum())
    losses = int((arr < -1e-9).sum())
    top_gain = sorted(sc_diffs, key=lambda x: -x[1])[:4]
    top_loss = sorted(sc_diffs, key=lambda x: x[1])[:4]

    print(
        f"\nPaired (masked - v2) across 21 scenes: mean={mean_d:+.4f}, "
        f"95% CI=[{mean_d-half:+.4f}, {mean_d+half:+.4f}], W/T/L={wins}/{ties}/{losses}",
        flush=True,
    )
    print(f"Top gains:  {[(sc, round(d, 4)) for sc, d, _, _ in top_gain]}", flush=True)
    print(f"Top losses: {[(sc, round(d, 4)) for sc, d, _, _ in top_loss]}", flush=True)

    payload = dict(
        v2={k: v for k, v in v2.items() if k != 'rows'},
        masked={k: v for k, v in mk.items() if k != 'rows'},
        paired_diff=dict(
            mean=mean_d,
            ci95=[mean_d - half, mean_d + half],
            wtl=[wins, ties, losses],
            top_gains=[[int(sc), float(d), float(u0), float(u1)] for sc, d, u0, u1 in top_gain],
            top_losses=[[int(sc), float(d), float(u0), float(u1)] for sc, d, u0, u1 in top_loss],
            per_scene=[[int(sc), float(d), float(u0), float(u1)] for sc, d, u0, u1 in sc_diffs],
        ),
    )
    out_file = OUT / 'summary.json'
    out_file.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Saved {out_file}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
