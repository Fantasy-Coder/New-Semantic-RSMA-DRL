"""Read-only semantic packing headroom diagnostic (train dev 21 scenes, 509 states).

Fixes the exact same microMix 40 dB, NoFB-Rel, driving_objective, legacy8=False
math-search winning candidate (mode, ids, cap, W) at each of the 509 common-replay states,
and compares the current greedy ratio packer against alternative semantic preferences
and an exact per-stream 0-1 knapsack (using ONLY online predicted gains).

Also reports an offline oracle-knapsack check (using TRUE driving utility for packing)
to separate packing-algorithm headroom from semantic-prediction headroom.

No training, no model edits, no blind split.
Run: python -u -B -m downlink.packing_headroom
"""
import collections, json
from unittest.mock import patch
import numpy as np
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from .hppo_pilot import a, TRAIN, reference, utility, observe
from .open_budget import HEADER


def build_orders_pref(group, done, parts, pref, tab=None):
    """Build per-stream candidate list with a given semantic ordering preference."""
    public = collections.defaultdict(list)
    private = [[] for _ in group]
    for i, s in enumerate(group):
        for k, o in s['o'].items():
            old = done[i].get(k, 0)
            for j in (1, 2):
                if j <= old:
                    continue
                if pref == 'oracle_true':
                    gain = float(tab[i][k][j] - tab[i][k][old])
                else:
                    gain = float((o['base'][j] - o['base'][old]) * o['rel'])
                if gain <= 0:
                    continue
                if pref == 'rel_boost':
                    gain *= float(o['rel'])
                left = int(o['c'][j]) - parts[i].get((k, j), 0)
                if left <= 0:
                    continue
                key = (k, j, left)
                public[key].append((i, gain))
                private[i].append((key, [(i, gain)]))

    def sort_key(item, is_common):
        (k, j, left), users = item
        g_sum = sum(g_v for _, g_v in users)
        if pref == 'box_first':
            return (0 if j == 1 else 1, -g_sum / (left + HEADER))
        if pref == 'hull_first':
            return (0 if j == 2 else 1, -g_sum / (left + HEADER))
        if pref == 'raw_gain':
            return (-g_sum, left)
        if pref == 'shared_boost' and is_common:
            return (-g_sum * (1.0 + 0.5 * (len(users) - 1)) / (left + HEADER),)
        return (-g_sum / (left + HEADER),)

    return [sorted(public.items(), key=lambda x: sort_key(x, True))] + [
        sorted(p, key=lambda x: sort_key(x, False)) for p in private
    ]


def pack_stream_knapsack(order, room_bits, used, i_user):
    """Exact 0-1 integer knapsack over byte-units (8-bit) for complete items in one stream.
    Falls back to greedy partial fill in leftover room (matching standard packer behavior).
    Note: enforces at most one representation j per object k per recipient.
    """
    cap_b = room_bits // 8
    avail = []
    for (k, j, left), users in order:
        if i_user < 0:
            users = [(u, g_v) for u, g_v in users if (u, k) not in used]
            if not users:
                continue
        else:
            if (i_user, k) in used:
                continue
        cost_b = (HEADER + left) // 8
        if cost_b <= cap_b:
            avail.append(((k, j, left), users, cost_b, sum(g_v for _, g_v in users)))

    # Keep only the highest-value item per unique object k if very large? Here |avail| <= ~25
    # Exact DP with simple conflict check: group by object k (at most 1 of box/hull per k!)
    by_obj = collections.defaultdict(list)
    for it in avail:
        by_obj[it[0][0]].append(it)

    dp = {0: (0.0, [])}
    for k, group_items in by_obj.items():
        new_dp = dict(dp)
        for w, (val, chosen) in dp.items():
            for it in group_items:
                nw = w + it[2]
                if nw <= cap_b:
                    nv = val + it[3]
                    if nw not in new_dp or nv > new_dp[nw][0]:
                        new_dp[nw] = (nv, chosen + [it])
        # Prune dominated states (keep Pareto frontier by weight)
        best_v = -1.0
        pruned = {}
        for w in sorted(new_dp):
            if new_dp[w][0] > best_v:
                best_v = new_dp[w][0]
                pruned[w] = new_dp[w]
        dp = pruned

    best_w = max(dp, key=lambda w: dp[w][0]) if dp else 0
    chosen = dp[best_w][1] if dp else []
    room = room_bits
    items = []
    gain = progress = 0.0
    for (k, j, left), users, _, _ in chosen:
        room -= HEADER + left
        for u, g_v in users:
            used[u, k] = (j, left)
            items.append((u, k, j, left, left))
            gain += g_v

    # Fill leftover space with at most one partial fragment (same rule as greedy)
    if room > HEADER:
        for (k, j, left), users in order:
            if room <= HEADER:
                break
            if i_user < 0:
                users = [(u, g_v) for u, g_v in users if (u, k) not in used]
                if not users:
                    continue
            else:
                prior = used.get((i_user, k))
                if prior:
                    if prior[0] != j or prior[1] >= left:
                        continue
                    left -= prior[1]
            take = min(left, room - HEADER)
            if take <= 0:
                continue
            room -= HEADER + take
            for u, g_v in users:
                used[u, k] = (j, take)
                items.append((u, k, j, take, left))
                if take == left:
                    gain += g_v
                else:
                    progress += take
            break
    return (room_bits - room, items, i_user < 0), gain, progress


def pack_fixed_candidate(group, state, mode, ids, cap, pref, tab=None):
    """Pack a FIXED (mode, ids, cap) candidate using the requested preference or exact knapsack."""
    done, parts = state
    use_kp = pref in ('knapsack_dp', 'oracle_true')
    orders = build_orders_pref(group, done, parts, pref, tab=tab)
    used = {}
    packets = []
    gain = progress = 0.0
    for i in [-1] + ids:
        c_bits = float(cap[:, 0].min()) if i < 0 else float(cap[i, 1])
        room = start = int(c_bits) // 8 * 8
        if use_kp and room > HEADER:
            pkt, g_s, p_s = pack_stream_knapsack(orders[i + 1], room, used, i)
            if not pkt[1] and (i >= 0 or mode != 'P'):
                return None
            packets.append(pkt)
            gain += g_s
            progress += p_s
            continue

        items = []
        for (k, j, left), users in orders[i + 1]:
            if room <= HEADER:
                break
            if i < 0:
                users = [(u, g_v) for u, g_v in users if (u, k) not in used]
                if not users:
                    continue
            prior = used.get((i, k))
            if prior:
                if prior[0] != j or prior[1] >= left:
                    continue
                left -= prior[1]
            take = min(left, room - HEADER)
            room -= HEADER + take
            for u, g_v in users:
                used[u, k] = (j, take)
                items.append((u, k, j, take, left))
                if take == left:
                    gain += g_v
                else:
                    progress += take
        if not items and (i >= 0 or mode != 'P'):
            return None
        packets.append((start - room, items, i < 0))
    return ((gain, progress), packets, 0, (mode == 'M', False, mode))


def paired_ci(diff):
    arr = np.asarray(diff, dtype=float)
    m = float(arr.mean())
    if len(arr) < 2:
        return m, m, m, int((arr > 0).sum()), len(arr)
    se = arr.std(ddof=1) / np.sqrt(len(arr))
    h = float(student_t.ppf(0.975, len(arr) - 1) * se)
    return m, m - h, m + h, int((arr > 0).sum()), len(arr)


def main():
    model, groups = a.data()
    assert len(groups) == 105 and not (set(TRAIN) & {g[0]['sc'] for g in groups})
    prefs = ['greedy_ratio', 'box_first', 'hull_first', 'raw_gain', 'rel_boost', 'shared_boost', 'knapsack_dp', 'oracle_true']
    records = []

    for idx_g, g in enumerate(groups, 1):
        a.encode(model, g)
        tab = reference(g)
        state = a.empty(g)
        led = {}
        for t, (H, G, post) in enumerate(a.slots(g)):
            if observe(g, state, H, t) is None:
                continue
            cand, W = a.fast(g, H, post, t, 'CPM', legacy8=False)
            winner = a.select(g, state, 'CPM', cand)
            mode, ids, cap, ci = cand[winner[2]]
            w = W[ci]
            init_u = utility(tab, state[0])

            row = dict(sc=g[0]['sc'], fr=g[0]['fr'], t=t, mode=mode, vals={}, pred={})
            for p in prefs:
                act = winner if p == 'greedy_ratio' else pack_fixed_candidate(g, state, mode, ids, cap, p, tab=tab)
                if act is None:
                    row['vals'][p] = 0.0
                    row['pred'][p] = 0.0
                else:
                    d_t, _, _ = a.apply(state, led, act, 'CPM', w, G, t)
                    row['vals'][p] = float(100.0 * (utility(tab, d_t[0]) - init_u))
                    row['pred'][p] = float(act[0][0] * 100.0 / len(g))
            records.append(row)

            # Advance along pure common trajectory (matching mode_check.py 509 states)
            c_act = a.select(g, state, 'C', cand)
            if c_act:
                state, led, _ = a.apply(state, led, c_act, 'CPM', W[c_act[2]], G, t)
        if idx_g % 25 == 0 or idx_g == len(groups):
            print(f"  progress {idx_g}/{len(groups)} snaps ({len(records)} states)", flush=True)

    sc_list = sorted({r['sc'] for r in records})
    lines = [f"Semantic Packing Headroom Diagnostic (microMix 40 dB, NoFB-Rel, {len(records)} states / {len(sc_list)} scenes)"]
    lines.append("Fixed math-search winning (mode, ids, cap, W) per state; varies ONLY packing rule.\n")
    lines.append(f"{'packer':14s} | {'true_util*100':13s} | {'pred_util*100':13s} | {'vs greedy (95% CI, scene)':34s} | {'win':6s}")
    base_sc = np.array([np.mean([r['vals']['greedy_ratio'] for r in records if r['sc'] == sc]) for sc in sc_list])
    for p in prefs:
        tv = float(np.mean([r['vals'][p] for r in records]))
        pv = float(np.mean([r['pred'][p] for r in records]))
        p_sc = np.array([np.mean([r['vals'][p] for r in records if r['sc'] == sc]) for sc in sc_list])
        m, lo, hi, w, tot = paired_ci(p_sc - base_sc)
        ci_s = "baseline" if p == 'greedy_ratio' else f"{m:+.5f} [{lo:+.5f}, {hi:+.5f}]"
        tag = " (oracle)" if p == 'oracle_true' else ""
        lines.append(f"{p+tag:14s} | {tv:13.5f} | {pv:13.5f} | {ci_s:34s} | {w:2d}/{tot:<3d}")

    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    out_dir = a.OUT / 'hppo_gae'
    out_dir.mkdir(exist_ok=True)
    (out_dir / 'packing_headroom.txt').write_text(txt, encoding='utf-8')
    (out_dir / 'packing_headroom.json').write_text(json.dumps(records), encoding='utf-8')


if __name__ == '__main__':
    with threadpool_limits(1), patch.object(a.ar, 'N', a.NOISE), patch.object(a.ar.phy, 'PT', a.PT):
        main()
