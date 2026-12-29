"""Read-only admission experiment on train split ONLY (EVAL_SCENES=[15,26,39,49,59,72,86]).
Never touches val or test splits, never modifies existing project files.
Run: python -B -m downlink.probe_receiver_gap
"""
import collections
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from downlink.joint_screen import load, channel, score, EVAL_SCENES
from downlink.final_probe import candidates, actions, step
from downlink.open_budget import HEADER

CAL_SCENES = EVAL_SCENES[:3]   # [15, 26, 39]
VAL_SCENES = EVAL_SCENES[3:]   # [49, 59, 72, 86]


def part1_local_obs_analysis(groups):
    print("=== PART 1: Local LiDAR Count len(l) vs True BEV ΔIoU (train EVAL_SCENES) ===")
    buckets = [
        ("0 pts", lambda c: c == 0),
        ("1-2 pts", lambda c: 1 <= c <= 2),
        ("3-4 pts", lambda c: 3 <= c <= 4),
        ("5-9 pts", lambda c: 5 <= c <= 9),
        ("10-19 pts", lambda c: 10 <= c <= 19),
        ("20-49 pts", lambda c: 20 <= c <= 49),
        ("50+ pts", lambda c: c >= 50),
    ]
    rows = collections.defaultdict(list)
    for g in groups:
        for s in g:
            if not s['o']:
                continue
            ch = dict.fromkeys(s['o'], 1)
            base_v = {k: score(s, ch | {k: 0}) for k in s['o']}
            box_v = {k: score(s, ch | {k: 1}) for k in s['o']}
            hull_v = {k: score(s, ch | {k: 2}) for k in s['o']}
            for k, o in s['o'].items():
                lc = o['f'][6]
                d_box = (box_v[k] - base_v[k]) * 100
                d_hull = (hull_v[k] - base_v[k]) * 100
                d_bh = (hull_v[k] - box_v[k]) * 100
                for name, fn in buckets:
                    if fn(lc):
                        rows[name].append((d_box, d_hull, d_bh, o['c'][2]))
                        break
    print(f"{'bucket':10s} | {'n':5s} | {'d(0->box)':9s} | {'d(0->hull)':10s} | {'d(b->h)':8s} | {'hullBit':7s}")
    for name, _ in buckets:
        vals = np.array(rows[name]) if rows[name] else np.zeros((0, 4))
        if len(vals):
            print(f"{name:10s} | {len(vals):5d} | {vals[:,0].mean():+8.3f}pp| {vals[:,1].mean():+9.3f}pp| "
                  f"{vals[:,2].mean():+7.3f}pp| {vals[:,3].mean():7.0f}")

    print("\n--- Demand overlap & feedback overhead (train EVAL_SCENES, hull bits) ---")
    for name, thresh in [("cur (all)", 1e9), ("blind20", 20), ("blind10", 10), ("blind5", 5)]:
        act_c, multi_c, obj_c, uniq_o, uniq_b, jacc, u_bits, s_bits, reuse, fb_bits = ([] for _ in range(10))
        for g in groups:
            dem = []
            bits_map = {}
            fb_snap = 0
            for s in g:
                # 16-bit obj ID + 4-bit quantized local count = 20 bit/obj feedback
                fb_snap += len(s['o']) * 20
                d = set()
                for k, o in s['o'].items():
                    bits_map[k] = o['c'][2]
                    if o['f'][6] < thresh:
                        d.add(k)
                dem.append(d)
                obj_c.append(len(d))
            ne = [d for d in dem if d]
            act_c.append(len(ne))
            multi_c.append(1.0 if len(ne) >= 2 else 0.0)
            fb_bits.append(fb_snap)
            union = set().union(*dem) if dem else set()
            if union:
                cnt = collections.Counter(k for d in dem for k in d)
                ub = sum(bits_map[k] for k in union if cnt[k] == 1)
                tb = sum(bits_map[k] for k in union)
                sb = sum(bits_map[k] for d in dem for k in d)
                uniq_o.append(sum(1 for k in union if cnt[k] == 1) / len(union))
                uniq_b.append(ub / tb)
                u_bits.append(tb)
                s_bits.append(sb)
                reuse.append(sb / tb)
                for i in range(len(dem)):
                    for j in range(i + 1, len(dem)):
                        a, b = dem[i], dem[j]
                        if a or b:
                            jacc.append(len(a & b) / len(a | b))
        print(f"{name:10s} | act={np.mean(act_c):.2f} P>=2={np.mean(multi_c)*100:4.0f}% obj/c={np.mean(obj_c):4.2f} "
              f"uniqO={np.mean(uniq_o)*100:4.1f}% uniqB={np.mean(uniq_b)*100:4.1f}% J={np.mean(jacc):.3f} "
              f"union={np.mean(u_bits):5.0f}b sum={np.mean(s_bits):6.0f}b reuse={np.mean(reuse):.2f}x fb={np.mean(fb_bits):3.0f}b")


def part2_calibrate_backoffs(cal_groups):
    print("\n=== PART 2: Objective err=0.1 Backoff Calibration on CAL_SCENES [15,26,39] ===")
    rng = np.random.default_rng(2026)
    samples = collections.defaultdict(list)  # key -> list of (est, true)
    corr_bins = collections.defaultdict(list)  # for multi-user private: (rho_bin, est, true)
    for g in cal_groups:
        for draw in range(2):
            H, G = next(channel(g, 0.1, rng))
            if len(H) < 2:
                continue
            # compute normalized pairwise spatial correlation of H
            Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
            corr = np.abs(Hn @ Hn.conj().T)
            slot = candidates(H, G, 'CPM')
            for mode, ids, e, a, var in slot:
                if var:
                    continue
                if mode == 'C':
                    est = float(e[:, 0].min())
                    tru = float(a[:, 0].min())
                    if est > 0:
                        samples['common_pure'].append((est, tru))
                elif mode == 'M':
                    est = float(e[:, 0].min())
                    tru = float(a[:, 0].min())
                    if est > 0:
                        samples['common_mixed'].append((est, tru))
                if len(ids) == 1:
                    i = ids[0]
                    est = float(e[i, 1])
                    tru = float(a[i, 1])
                    if est > 0:
                        samples['priv_single'].append((est, tru))
                elif len(ids) >= 2:
                    sub_corr = corr[np.ix_(ids, ids)]
                    np.fill_diagonal(sub_corr, 0.0)
                    max_rho = float(sub_corr.max())
                    for i in ids:
                        est = float(e[i, 1])
                        tru = float(a[i, 1])
                        if est > 0:
                            samples['priv_multi_all'].append((est, tru))
                            if len(ids) == 2:
                                samples['priv_multi_2'].append((est, tru))
                            else:
                                samples['priv_multi_3+'].append((est, tru))
                            if mode == 'P':
                                samples['priv_multi_P'].append((est, tru))
                            else:
                                samples['priv_multi_M'].append((est, tru))
                            rb = 'rho<0.5' if max_rho < 0.5 else ('0.5-0.8' if max_rho < 0.8 else 'rho>=0.8')
                            corr_bins[rb].append((est, tru))

    betas = np.round(np.arange(0.10, 1.00, 0.05), 2)
    best = {}
    print(f"{'stream':15s} | {'n':6s} | {'best_b':6s} | {'outage@b*':9s} | {'goodput@b*':10s} | {'goodput@0.1':11s} | {'goodput@0.5':11s} | {'goodput@0.95':12s}")
    for key in ['common_pure', 'common_mixed', 'priv_single', 'priv_multi_all', 'priv_multi_2', 'priv_multi_3+', 'priv_multi_P', 'priv_multi_M']:
        arr = np.array(samples[key])
        if len(arr) == 0:
            continue
        est, tru = arr[:, 0], arr[:, 1]
        ratio = tru / est
        gps = [float(np.mean(b * est * (tru >= b * est))) for b in betas]
        idx = int(np.argmax(gps))
        bstar = float(betas[idx])
        outstar = float(np.mean(ratio < bstar))
        gp01 = float(np.mean(0.10 * est * (tru >= 0.10 * est)))
        gp05 = float(np.mean(0.50 * est * (tru >= 0.50 * est)))
        gp95 = float(np.mean(0.95 * est * (tru >= 0.95 * est)))
        best[key] = (bstar, outstar, gps[idx])
        print(f"{key:15s} | {len(arr):6d} | {bstar:6.2f} | {outstar*100:8.1f}% | {gps[idx]:10.3f} | "
              f"{gp01:11.3f} | {gp05:11.3f} | {gp95:12.3f}")

    print("\n--- Multi-user private stratified by max pairwise channel correlation rho ---")
    for rb in ['rho<0.5', '0.5-0.8', 'rho>=0.8']:
        arr = np.array(corr_bins[rb])
        if len(arr) == 0:
            continue
        ratio = arr[:, 1] / arr[:, 0]
        gps = [float(np.mean(b * arr[:, 0] * (arr[:, 1] >= b * arr[:, 0]))) for b in betas]
        idx = int(np.argmax(gps))
        print(f"  {rb:8s}: n={len(arr):6d}, best_b={betas[idx]:.2f}, outage={np.mean(ratio<betas[idx])*100:4.1f}%, "
              f"goodput_bits={gps[idx]:.1f}, ratio P10/P50={np.percentile(ratio,10):.2f}/{np.percentile(ratio,50):.2f}")

    # Return objective calibrated tuple: (common_pure, [priv_single, priv_multi_all])
    return (best['common_pure'][0], [best['priv_single'][0], best['priv_multi_all'][0]])


def delivery_actions(group, rem, slot, pol, bc, bp, split=True):
    """Greedy delivery-bit scheduler for blind10 hull packets (matching GPT's read-only check)."""
    # rem: list of dict {k: left_bits} for each user
    # Build per-stream candidate lists
    need_c = {}
    need_u = [{} for _ in group]
    for u, d in enumerate(rem):
        for k, left in d.items():
            if left <= 0:
                continue
            need_c.setdefault(k, []).append((u, left))
            need_u[u][k] = left
    # active users with remaining demand
    act_users = {u for u, d in enumerate(rem) if any(v > 0 for v in d.values())}
    if not act_users:
        return None
    # sort common by (num users needing k * min left) desc, simple useful-bit priority
    c_order = sorted(need_c.items(), key=lambda kv: (len(kv[1]), kv[1][0][1]), reverse=True)
    for mode, ids, e, a, var in slot:
        if mode not in pol:
            continue
        if any(i not in act_users for i in ids):
            continue
        used = {}
        packets = []
        gain = 0.0
        joint = False
        for i in [-1] + ids:
            if i < 0:
                # only active users need to decode common stream
                au = sorted(act_users)
                cap = e[au, 0].min() * bc if mode != 'P' else 0.0
            else:
                cap = e[i, 1] * bp[int(len(ids) > 1)]
            room = start = int(cap) // 8 * 8
            items = []
            if i < 0:
                for k, users in c_order:
                    if room <= HEADER:
                        break
                    # take max left? no, deliver common prefix up to min(left) for users needing k
                    u_avail = [(u, l) for u, l in users if (u, k) not in used and l > 0]
                    if not u_avail:
                        continue
                    target = max(l for _, l in u_avail)
                    take = min(target, room - HEADER)
                    room -= HEADER + take
                    for u, l in u_avail:
                        t_u = min(take, l)
                        used[u, k] = t_u
                        items.append((u, k, t_u, l))
                        gain += t_u
            else:
                u_order = sorted(need_u[i].items(), key=lambda kv: kv[1], reverse=True)
                for k, left in u_order:
                    if room <= HEADER:
                        break
                    prior = used.get((i, k), 0)
                    if prior:
                        if not split or prior >= left:
                            continue
                        left -= prior
                        joint = True
                    take = min(left, room - HEADER)
                    room -= HEADER + take
                    used[i, k] = prior + take
                    items.append((i, k, take, left))
                    gain += take
            if not items and (i >= 0 or mode != 'P'):
                break
            packets.append((start - room, items))
        else:
            yield gain, packets, a, (mode == 'M', joint)


def eval_delivery(blocks, pol, bc, bp, split=True, thresh=10):
    slots_used = []
    mixed_c = split_c = 0
    for g, seq in blocks:
        rem = [{k: o['c'][2] for k, o in s['o'].items() if o['f'][6] < thresh} for s in g]
        used = 5
        for t, slot in enumerate(seq):
            if not any(v > 0 for d in rem for v in d.values()):
                used = t
                break
            acts = list(delivery_actions(g, rem, slot, pol, bc, bp, split=split))
            if not acts:
                continue
            best = max(acts, key=lambda x: x[0])
            _, packets, a, (mx, sp) = best
            if mx:
                mixed_c += 1
            if sp:
                split_c += 1
            c_size = packets[0][0]
            for idx, (size, items) in enumerate(packets):
                for u, k, take, left in items:
                    if c_size > a[u, 0] or (idx and size > a[u, 1]):
                        continue
                    rem[u][k] = max(0, rem[u][k] - take)
        else:
            if not any(v > 0 for d in rem for v in d.values()):
                used = 5
        done = not any(v > 0 for d in rem for v in d.values())
        slots_used.append((used, done))
    arr = np.array([u for u, _ in slots_used])
    done_arr = np.array([d for _, d in slots_used])
    return arr, done_arr, mixed_c, split_c


def fit_et(cal_groups, blind_thresh=None):
    X, Y = [], []
    for g in cal_groups:
        for s in g:
            if not s['o']:
                continue
            ch = dict.fromkeys(s['o'], 1)
            for k, o in s['o'].items():
                if blind_thresh is not None and o['f'][6] >= blind_thresh:
                    continue
                v = np.array([score(s, ch | {k: j}) for j in range(3)])
                X.append(o['f'])
                Y.append(v - v[0])
    return ExtraTreesRegressor(n_estimators=40, min_samples_leaf=8, random_state=0).fit(X, Y)


def score_blind_iou(s, done_map, thresh=10):
    """BEV IoU evaluated ONLY on the region of blind10 targets + base, for comparison."""
    q = s['b'].copy()
    gt_mask = np.zeros_like(s['g'])
    for k, o in s['o'].items():
        if o['f'][6] < thresh:
            q[o['m'][done_map.get(k, 0)]] = True
            gt_mask[o['m'][2]] = True
    # restrict IoU to union of blind10 target regions (avoid diluting with non-blind targets)
    g_sub = s['g'] & gt_mask
    q_sub = q & gt_mask
    if not gt_mask.any():
        return score(s, done_map)
    return float((q_sub & g_sub).sum() / max(1, (q_sub | g_sub).sum()))


def eval_iou(blocks, pol, bc, bp, model, blind_thresh=10):
    ring_ious, blind_ious = [], []
    mixed_c = split_c = 0
    for g, seq in blocks:
        # restrict candidate objects to blind_thresh if set
        gg = []
        for s in g:
            o_sub = {}
            for k, o in s['o'].items():
                if blind_thresh is None or o['f'][6] < blind_thresh:
                    oo = dict(o)
                    oo['ET'] = model.predict([o['f']])[0]
                    o_sub[k] = oo
            ss = dict(s)
            ss['o'] = o_sub
            gg.append(ss)
        state = ([{} for _ in gg], [{} for _ in gg])
        r_trace, b_trace = [], []
        for t, slot in enumerate(seq):
            acts = list(actions(gg, state, slot, pol, True, True, bc, bp, levels=(1, 2)))
            if acts:
                best = max(acts, key=lambda x: x[0])
                mx, sp, _ = best[3]
                mixed_c += int(mx)
                split_c += int(sp)
                state = step(state, best, True)
            r_trace.append(np.mean([score(s_orig, d) for s_orig, d in zip(g, state[0])]))
            b_trace.append(np.mean([score_blind_iou(s_orig, d, 10) for s_orig, d in zip(g, state[0])]))
        ring_ious.append(np.mean(r_trace) * 100)
        blind_ious.append(np.mean(b_trace) * 100)
    return float(np.mean(ring_ious)), float(np.mean(blind_ious)), mixed_c, split_c


def main():
    data = load([('train', i) for i in EVAL_SCENES])
    groups_map = collections.defaultdict(list)
    for s in data:
        groups_map[s['sc'], s['fr']].append(s)
    groups = [groups_map[k] for k in sorted(groups_map)]
    cal_groups = [g for g in groups if g[0]['sc'] in CAL_SCENES]
    val_groups = [g for g in groups if g[0]['sc'] in VAL_SCENES]
    print(f"Loaded train-only: {len(cal_groups)} cal snapshots {CAL_SCENES}, {len(val_groups)} val snapshots {VAL_SCENES}")

    part1_local_obs_analysis(groups)
    cal_back = part2_calibrate_backoffs(cal_groups)
    print(f"\nObjective calibrated err=0.1 backoffs: bc={cal_back[0]}, bp={cal_back[1]} (legacy: bc=0.95, bp=[0.95, 0.1])")

    # Fit ET on CAL_SCENES with local count feature included
    model_blind = fit_et(cal_groups, blind_thresh=10)

    print("\n=== PART 3A: Held-out Train VAL_SCENES [49,59,72,86] — blind10 Delivery Slots ===")
    for err in [0.0, 0.1]:
        rng = np.random.default_rng(84)
        blocks = [(g, [candidates(h if err else v, v, 'CPM') for h, v in channel(g, 0.1, rng)]) for g in val_groups]
        configs = [('perfect', (1.0, [1.0, 1.0]))] if err == 0.0 else [
            ('legacy(0.95,0.95,0.10)', (0.95, [0.95, 0.10])),
            (f'calib({cal_back[0]},{cal_back[1][0]},{cal_back[1][1]})', cal_back),
        ]
        for cname, (bc, bp) in configs:
            print(f"\n  err={err} [{cname}]")
            res = {}
            for name, pol, sp in [('Common', 'C', False), ('SDMA', 'P', False), ('Switch', 'CP', False), ('RSMA', 'CPM', True)]:
                arr, done, mx, spt = eval_delivery(blocks, pol, bc, bp, split=sp, thresh=10)
                res[name] = arr
                print(f"    {name:7s}: mean={arr.mean():.2f}ms  <=1ms:{(arr<=1).mean()*100:4.0f}%  <=2ms:{(arr<=2).mean()*100:4.0f}%  "
                      f"<=5ms:{done.mean()*100:4.0f}%  mixed={mx:2d}  split={spt:2d}")
            for ref in ['Common', 'Switch']:
                d = res[ref] - res['RSMA']
                print(f"    RSMA vs {ref}: faster={int((d>0).sum())}, tie={int((d==0).sum())}, slower={int((d<0).sum())}")

    print("\n=== PART 3B: Held-out Train VAL_SCENES [49,59,72,86] — Graded Semantic BEV IoU (blind10) ===")
    for err in [0.0, 0.1]:
        rng = np.random.default_rng(84)
        blocks = [(g, [candidates(h if err else v, v, 'CPM') for h, v in channel(g, 0.1, rng)]) for g in val_groups]
        configs = [('perfect', (1.0, [1.0, 1.0]))] if err == 0.0 else [
            ('legacy(0.95,0.95,0.10)', (0.95, [0.95, 0.10])),
            (f'calib({cal_back[0]},{cal_back[1][0]},{cal_back[1][1]})', cal_back),
        ]
        for cname, (bc, bp) in configs:
            print(f"\n  err={err} [{cname}]")
            for name, pol in [('Common', 'C'), ('SDMA', 'P'), ('Switch', 'CP'), ('RSMA', 'CPM')]:
                r_iou, b_iou, mx, spt = eval_iou(blocks, pol, bc, bp, model_blind, blind_thresh=10)
                print(f"    {name:7s}: fullRingIoU={r_iou:.3f}%  blind10IoU={b_iou:.3f}%  mixed={mx:2d}  split={spt:2d}")


if __name__ == '__main__':
    main()
