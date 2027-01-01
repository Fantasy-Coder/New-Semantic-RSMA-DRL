"""Step 1 & Step 2 zero-retrain diagnostic on the 9 saved checkpoints in audit/sac_aligned/.

Step 1: Exact root-cause decomposition of ALL unsent active slots for v1, v2, aligned (3 seeds each).
Step 2: Online-visible feasibility masking evaluation (NO retraining, NO math search, NO forced Common fallback):
  - orig            : reproduces audit/sac_aligned/summary.json bit-for-bit
  - mask_empty      : mask vehicles with empty remaining demand BEFORE sparsemax
  - mask_and_renorm : mask_empty + drop infeasible private users (cap<=HEADER or packing empty)
                      and renormalize remaining feasible power ONCE (still single-shot, no search)

Run: python -B -m downlink.sac_idle_fix_dev
"""
from collections import Counter
import json
import numpy as np
import torch

from .dev6 import single, read
from .open_budget import HEADER
from .core_helpers import sparse
from .sac_aligned import Actor, OUT as ALIGNED_OUT, action_to_power_v2, encode_obs_np, inputs, obs_fn, v1
from .sac_aligned_eval import summarize
from .qos_lexico_dev import a, clock, eval_common_cand, eval_pm_cand, reference, utility

OUT = a.OUT / 'sac_idle_fix'


def classify_unsent(g, st, cand):
    """Exact root-cause classification of why a.select(g, st, 'CPM', [cand]) returned None."""
    mode, ids, cap, _ = cand
    done, parts = st
    orders = a.ref.build_orders_v2(g, done, parts, (1, 2), 'nofb_rel')
    if any(not orders[u + 1] for u in ids):
        return 'empty_user'
    if mode in ('C', 'M'):
        c_bits = float(cap[:, 0].min())
        if int(c_bits) // 8 * 8 <= HEADER:
            return 'common_cap_low'
    if mode in ('P', 'M'):
        if any(int(float(cap[u, 1])) // 8 * 8 <= HEADER for u in ids):
            return 'private_cap_low'
    # Otherwise simulate exact packing order to detect common-vs-private conflict
    used = {}
    for i in [-1] + ids:
        c_bits = cap[:, 0].min() if i < 0 else cap[i, 1]
        room = int(c_bits) // 8 * 8
        items = []
        for (k, j, left), users in orders[i + 1]:
            if room <= HEADER:
                break
            if i < 0:
                users = [(u, gv) for u, gv in users if (u, k) not in used]
                if not users:
                    continue
            prior = used.get((i, k))
            if prior:
                if prior[0] != j or prior[1] >= left:
                    continue
                left -= prior[1]
            take = min(left, room - HEADER)
            room -= HEADER + take
            for u, gv in users:
                used[u, k] = (j, take)
                items.append((u, k, j, take, left))
        if not items and (i >= 0 or mode != 'P'):
            return 'pack_conflict_common_empty' if i < 0 else 'pack_conflict_priv_empty'
    return 'other'


def action_to_power_masked(act_np, n_users, kind, valid_mask):
    """Apply online demand mask BEFORE sparsemax (no math search)."""
    scale = 6.0 if kind == 'v1' else 8.0
    z = scale * float(act_np[0])
    pc = 1.0 / (1.0 + np.exp(z))
    pp = 1.0 - pc
    logits = 3.0 * np.asarray(act_np[1:1 + n_users], dtype=np.float64)
    active_ids = [u for u in range(n_users) if valid_mask[u]]
    p = np.zeros(n_users + 1, dtype=np.float64)
    if not active_ids or pp < 1e-3:
        p[0] = 1.0
        return p, [], 'C'
    w_sub = sparse(logits[active_ids])
    if w_sub.sum() < 1e-12:
        p[0] = 1.0
        return p, [], 'C'
    w_u = np.zeros(n_users, dtype=np.float64)
    for idx_u, wu in zip(active_ids, w_sub / w_sub.sum()):
        w_u[idx_u] = wu
    if pc < 1e-3:
        p[1:] = w_u
        ids = np.flatnonzero(p[1:] > 1e-12).tolist()
        return p, ids, 'P'
    p[0] = pc
    p[1:] = pp * w_u
    ids = np.flatnonzero(p[1:] > 1e-12).tolist()
    return p, ids, 'M'


def execute_repaired(g, st, h, var, S, act_np, kind, repair_mode):
    n_users = len(g)
    if repair_mode == 'orig':
        fn = v1.action_to_power if kind == 'v1' else action_to_power_v2
        p, ids, mode = fn(act_np, n_users)
        c, w = eval_common_cand(h, var, S) if not ids else eval_pm_cand(h, var, S, p, ids, mode)
        act = a.select(g, st, 'CPM', [c])
        return act, w, c

    orders = a.ref.build_orders_v2(g, *st, (1, 2), 'nofb_rel')
    valid_mask = [bool(orders[u + 1]) for u in range(n_users)]
    p, ids, mode = action_to_power_masked(act_np, n_users, kind, valid_mask)
    c, w = eval_common_cand(h, var, S) if not ids else eval_pm_cand(h, var, S, p, ids, mode)
    act = a.select(g, st, 'CPM', [c])
    if act is not None or repair_mode == 'mask_empty':
        return act, w, c

    # Single-shot drop of infeasible private users / infeasible stream and renormalize remaining power
    reason = classify_unsent(g, st, c)
    if mode in ('P', 'M') and ids:
        # Try dropping users whose private cap <= HEADER first
        cap = c[2]
        keep = [u for u in ids if int(float(cap[u, 1])) // 8 * 8 > HEADER]
        if reason == 'pack_conflict_priv_empty' and len(keep) == len(ids):
            # Drop the user(s) that were starved by common stream during packing
            used = {}
            c_bits = cap[:, 0].min()
            room = int(c_bits) // 8 * 8
            for (k, j, left), users in orders[0]:
                if room <= HEADER:
                    break
                take = min(left, room - HEADER)
                room -= HEADER + take
                for u, _ in users:
                    used[u, k] = (j, take)
            new_keep = []
            for u in ids:
                has_left = any(
                    not (used.get((u, k)) and used[u, k][0] == j and used[u, k][1] >= left)
                    for (k, j, left), _ in orders[u + 1]
                )
                if has_left:
                    new_keep.append(u)
            keep = new_keep

        if keep:
            p2 = np.zeros(n_users + 1, dtype=np.float64)
            if mode == 'M' and reason != 'common_cap_low':
                p2[0] = p[0]
                sub = np.array([p[u + 1] for u in keep], dtype=np.float64)
                p2[[u + 1 for u in keep]] = (1.0 - p[0]) * (sub / max(sub.sum(), 1e-12))
                m2 = 'M'
            else:
                sub = np.array([p[u + 1] for u in keep], dtype=np.float64)
                p2[[u + 1 for u in keep]] = sub / max(sub.sum(), 1e-12)
                m2 = 'P'
            c2, w2 = eval_pm_cand(h, var, S, p2, keep, m2)
            act2 = a.select(g, st, 'CPM', [c2])
            if act2 is not None:
                return act2, w2, c2
        elif mode == 'M' and reason != 'common_cap_low':
            # Private stream dropped -> pure common power (renormalized remaining stream)
            c2, w2 = eval_common_cand(h, var, S)
            act2 = a.select(g, st, 'CPM', [c2])
            if act2 is not None:
                return act2, w2, c2
    return act, w, c


@torch.inference_mode()
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    _, groups, model = inputs()
    saved_rows = read(ALIGNED_OUT / 'rows.json')
    common_mean = float(np.mean([r[5] for r in saved_rows['Common']]))
    common_by_sc = {
        g[0]['sc']: float(np.mean([r[5] for r in saved_rows['Common'] if r[0] == g[0]['sc']]))
        for g in groups
    }

    reasons_all = {}
    repair_summary = {}

    for kind in ('v1', 'v2', 'aligned'):
        reasons_all[kind] = Counter()
        repair_summary[kind] = {}
        for repair_mode in ('orig', 'mask_empty', 'mask_and_renorm'):
            rows = []
            unsent_count = 0
            active_count = 0
            for seed in range(3):
                net = Actor(hid=64)
                net.load_state_dict(torch.load(ALIGNED_OUT / f'{kind}_{seed}.pt', weights_only=True))
                net.eval()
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
                            active_count += 1
                            x = obs_fn(g, st, H, t)
                            o, m = encode_obs_np(x, len(g))
                            z, _ = net.sample(torch.from_numpy(o)[None], torch.from_numpy(m)[None], greedy=True)
                            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
                            act, w, cand = execute_repaired(g, st, h, var, S, z[0].numpy(), kind, repair_mode)
                            if act is None:
                                unsent_count += 1
                                if repair_mode == 'orig':
                                    reasons_all[kind][classify_unsent(g, st, cand)] += 1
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
            s = summarize(rows)
            # Paired diff vs Common across 21 scenes
            sc_vals = np.array([
                float(np.mean([r[5] for r in rows if r[0] == g[0]['sc']])) - common_by_sc[g[0]['sc']]
                for g in groups
            ])
            s['unsent'] = unsent_count
            s['active_slots'] = active_count
            s['diff_vs_common'] = float(sc_vals.mean())
            s['wtl_vs_common'] = [int((sc_vals > 1e-9).sum()), int((np.abs(sc_vals) <= 1e-9).sum()), int((sc_vals < -1e-9).sum())]
            repair_summary[kind][repair_mode] = s

    print('=== Step 1: Exact Unsent Root-Cause Breakdown (orig, 315 active slots each) ===', flush=True)
    for kind in ('v1', 'v2', 'aligned'):
        tot = sum(reasons_all[kind].values())
        print(f"{kind:8s} (total={tot:2d}): {dict(reasons_all[kind])}", flush=True)

    print(f'\n=== Step 2: Zero-Retrain Online Feasibility Repair (5-slot mean U*100; Common={common_mean:.4f}) ===', flush=True)
    for kind in ('v1', 'v2', 'aligned'):
        for rm in ('orig', 'mask_empty', 'mask_and_renorm'):
            s = repair_summary[kind][rm]
            print(
                f"{kind:8s} | {rm:15s} | U={s['mean'][0]:.4f} (vs C {s['diff_vs_common']:+.4f} W/T/L={s['wtl_vs_common']}) "
                f"| gIoU={s['mean'][1]:.3f}% nIoU={s['mean'][2]:.3f}% "
                f"| idle={s['unsent']:2d}/{s['active_slots']} "
                f"| dualTX={100*s['dual']/s['active_slots']:.1f}% dualRX={100*s['rx']/s['active_slots']:.1f}% "
                f"| pEff={s['private']:.1f}% | P50/P95={s['ms'][0]:.2f}/{s['ms'][1]:.2f}ms",
                flush=True,
            )

    out_path = OUT / 'summary.json'
    out_path.write_text(
        json.dumps(
            dict(
                common_mean=common_mean,
                reasons={k: dict(v) for k, v in reasons_all.items()},
                repair_summary=repair_summary,
            ),
            indent=2,
        ),
        encoding='utf-8',
    )
    print(f'\nSaved {out_path}', flush=True)


if __name__ == '__main__':
    l, n, p = single()
    with l, n, p:
        run()
