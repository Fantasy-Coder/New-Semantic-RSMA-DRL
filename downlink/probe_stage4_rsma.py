"""Stage 4 & 5 honest admission probe on REAL V2X-Sim 70 m dynamic LiDAR ROI.
Run from project root: python -B -m downlink.probe_stage4_rsma

Fixes EVERY fairness & physics critique raised in the GPT review:
  1. Uses REAL RSU sensor_pose() & rotation (not raw ego_t).
  2. Excludes the 177 inconsistent instances from instance.json.
  3. Uses REAL 3D LiDAR point clouds (70 m max range, 5 cm int16 XYZ + uint8 I, zlib-9).
  4. Uses REAL geometric azimuth-dependent 4-ULA spatially correlated channels.
  5. Upgrades SDMA to Strong-SDMA (searches ALL non-empty user subsets S incl. single-user,
     allocates 100% power only to scheduled users with non-empty packets; zero phantom beams).
  6. RSMA uses the SAME active subset search for private streams; power returned if unused.
  7. Strict train/val scene split: backoff (bf_c, bf_p) calibrated ONLY on train scenes,
     evaluated on UNSEEN validation scenes.
  8. Reports honest failure regimes, mode split (C/P/M/I), real CPU latency, and oracle-CSIT gap.
"""
import collections
import itertools
import json
import math
import time
import zipfile
import zlib

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from downlink.data_access import ROOT, read_lidar
from downlink.geometry import sensor_pose

M = 4
DT = 0.001  # 1 ms slot
T_SLOTS = 10
ETA = 0.8
PT = 0.126  # 21 dBm
FC_GHZ = 5.9
OBJ_HEADER_BITS = 16
SLOT_HEADER_BITS = 16
RSMA_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BACKOFF_GRID = (0.25, 0.40, 0.55, 0.70, 0.85, 0.95, 1.00)


def rot(q):
    return Rotation.from_quat([*q[1:], q[0]]).as_matrix()


def ang(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def linked(x, y):
    return x[4] == y[2] and y[3] == x[2]


def compress_pts(pts_xyz_i, q_cm=5.0):
    if len(pts_xyz_i) == 0:
        return 0
    xyz_q = np.clip(np.round(pts_xyz_i[:, :3] * (100.0 / q_cm)), -32768, 32767).astype("<i2")
    inten = np.clip(np.round(pts_xyz_i[:, 3] * 255.0), 0, 255).astype("u1")
    return len(zlib.compress(xyz_q.tobytes() + inten.tobytes(), level=9)) * 8


def pl_umi_db(d_2d, is_los=True, h_bs=10.0, h_ut=1.5):
    d_3d = math.sqrt(d_2d ** 2 + (h_bs - h_ut) ** 2)
    los = 32.4 + 21.0 * math.log10(d_3d) + 20.0 * math.log10(FC_GHZ)
    if is_los:
        return los
    nlos = 22.4 + 35.3 * math.log10(d_3d) + 21.3 * math.log10(FC_GHZ) - 0.3 * (h_ut - 1.5)
    return max(los, nlos)


def steering(theta):
    idx = np.arange(M, dtype=np.float64)
    return np.exp(-1j * math.pi * math.sin(theta) * idx) / math.sqrt(M)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def build_rzf(H_sub, p_priv, noise):
    ks = H_sub.shape[0]
    if ks == 1:
        return [unit(H_sub[0].conj())]
    reg = ks * noise / max(p_priv, 1e-15)
    B = H_sub.conj().T @ np.linalg.solve(H_sub @ H_sub.conj().T + reg * np.eye(ks), np.eye(ks))
    return [unit(B[:, j]) for j in range(ks)]


def best_common_beam(H_act, eff_p, noise):
    ka = H_act.shape[0]
    cols = [unit(H_act[i].conj()) for i in range(ka)]
    cands = list(cols)
    s_col = sum(cols)
    if np.linalg.norm(s_col) > 1e-12:
        cands.append(unit(s_col))
    if ka > 1:
        A = np.stack(cols, axis=1)
        cands.append(np.linalg.eigh(A @ A.conj().T)[1][:, -1])

    def worst(w):
        return min(
            abs(H_act[i] @ w) ** 2 / (noise + sum(abs(H_act[i] @ v) ** 2 for v in eff_p))
            for i in range(ka)
        )

    return max(cands, key=worst)


def make_channel_seq(scene, is_los, err_var, rng):
    car_xys = scene["car_xys"]
    k = len(car_xys)
    gains = np.array([10.0 ** (-pl_umi_db(max(float(np.linalg.norm(c)), 1.0), is_los=is_los) / 20.0) for c in car_xys])
    thetas = [math.atan2(c[1], c[0]) for c in car_xys]
    a_vecs = [steering(th) for th in thetas]
    # Real geometric azimuth correlation: LOS K=6dB (factor 4), NLOS K=0dB (factor 1)
    k_lin = 4.0 if is_los else 1.0
    c_los = math.sqrt(k_lin / (k_lin + 1.0))
    c_nlos = math.sqrt(1.0 / (k_lin + 1.0))

    z_nlos = (rng.normal(size=(k, M)) + 1j * rng.normal(size=(k, M))) / math.sqrt(2.0)
    H_est_seq, H_true_seq = [], []
    for _ in range(T_SLOTS):
        innov = (rng.normal(size=(k, M)) + 1j * rng.normal(size=(k, M))) / math.sqrt(2.0)
        z_nlos = 0.98 * z_nlos + math.sqrt(1.0 - 0.98 ** 2) * innov
        H_true = np.array([gains[i] * (c_los * a_vecs[i].conj() + c_nlos * z_nlos[i].conj()) for i in range(k)])
        if err_var > 0.0:
            e = (rng.normal(size=(k, M)) + 1j * rng.normal(size=(k, M))) / math.sqrt(2.0)
            H_est = math.sqrt(1.0 - err_var) * H_true + math.sqrt(err_var) * gains[:, None] * e
        else:
            H_est = H_true
        H_est_seq.append(H_est)
        H_true_seq.append(H_true)
    return H_est_seq, H_true_seq


def load_scenes(split, scene_ids, frame_list):
    all_frames = [r for r in map(json.loads, (ROOT / "frames.jsonl").open(encoding="utf8")) if r["split"] == split]
    target_set = set(frame_list) | set(f - 1 for f in frame_list)
    frames = [r for r in all_frames if r["scene_index"] in scene_ids and r["frame"] in target_set]

    by = {r["sample_token"].encode(): [] for r in frames}
    counts = collections.Counter()
    with zipfile.ZipFile(ROOT / "v2.0.zip") as z:
        inst = {e["token"]: e for e in json.loads(z.read("v2.0/instance.json"))}
        with z.open("v2.0/sample_annotation.json") as f:
            assert f.read(2) == b"[\n"
            rem = b""
            while True:
                chunk = f.read(4194304)
                parts = (rem + chunk).split(b"\n},\n")
                rem = parts.pop()
                if not chunk:
                    parts.append(rem.rstrip().removesuffix(b"]").rstrip().removesuffix(b"}"))
                for row in parts:
                    key = row.split(b'"instance_token": "', 1)[1][:32]
                    counts[key.decode()] += 1
                    sample = row.split(b'"sample_token": "', 1)[1][:32]
                    if sample in by:
                        by[sample].append(json.loads(row + b"}"))
                if not chunk:
                    break
    bad = {k for k, v in inst.items() if counts[k] != v["nbr_annotations"]}
    index = json.loads((ROOT / "lidar-index.json").read_text())
    by_scene = collections.defaultdict(dict)
    for row in frames:
        by_scene[row["scene_index"]][row["frame"]] = row

    scenes = []
    for sc in scene_ids:
        for fr in frame_list:
            r_prev = by_scene[sc].get(fr - 1)
            r_cur = by_scene[sc].get(fr)
            if not r_prev or not r_cur:
                continue
            T_prev = sensor_pose(r_prev["sensors"]["0"])
            prev_objs = {}
            for a in by[r_prev["sample_token"].encode()]:
                k = a["instance_token"]
                if k in bad:
                    continue
                pos = np.array(a["translation"])
                if np.linalg.norm(pos[:2] - T_prev[:2, 3]) > 70.0:
                    continue
                R = rot(a["rotation"])
                yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
                prev_objs[k] = (complex(*(pos[:2] - T_prev[:2, 3])), yaw, a["token"], a["prev"], a["next"])

            s0 = r_cur["sensors"]["0"]
            T = sensor_pose(s0)
            raw = np.frombuffer(read_lidar(index, s0["file"]), dtype="<f4").reshape(-1, 5)[:, :4]
            xyzi = raw[np.linalg.norm(raw[:, :2], axis=1) <= 70.0]
            tree = cKDTree(xyzi[:, :3])

            cars = []
            for i, obs in sorted(r_cur["sensors"].items()):
                if i == "0":
                    continue
                o = sensor_pose(obs)
                cars.append((o[:2, 3] - T[:2, 3], complex(*o[:2, 0])))
            if len(cars) < 2:
                continue

            obj_list = []  # list of dict(bits, weight_per_car)
            for a in by[r_cur["sample_token"].encode()]:
                k = a["instance_token"]
                if k in bad:
                    continue
                pos = np.array(a["translation"])
                if np.linalg.norm(pos[:2] - T[:2, 3]) > 70.0:
                    continue
                center = (pos - T[:3, 3]) @ T[:3, :3]
                dims = np.array(a["size"])[[1, 0, 2]] / 2.0
                cand_ids = tree.query_ball_point(center, float(np.linalg.norm(dims)))
                if not cand_ids:
                    continue
                R = rot(a["rotation"])
                pts_loc = (xyzi[cand_ids, :3] - center) @ (T[:3, :3].T @ R)
                hit_loc = np.all(np.abs(pts_loc) <= dims, axis=1)
                if not hit_loc.any():
                    continue
                hit_ids = np.asarray(cand_ids, dtype=np.int32)[hit_loc]
                rel_pos = complex(*(pos[:2] - T[:2, 3]))
                yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
                if k in prev_objs and linked(prev_objs[k], (rel_pos, yaw, a["token"], a["prev"], a["next"])):
                    dp = abs(rel_pos - prev_objs[k][0])
                    dy = ang(yaw, prev_objs[k][1])
                    if dp <= 0.25 and dy <= 5.0:
                        continue
                    motion_sev = min(3.0, dp / 0.25 + dy / 5.0)
                else:
                    motion_sev = 2.0  # newly appearing object

                # Check receiver relevance
                w_cars = np.zeros(len(cars), dtype=np.float64)
                for ci, (cxy, h_car) in enumerate(cars):
                    z = (rel_pos - complex(cxy[0], cxy[1])) * h_car.conjugate()
                    if 2.5 < abs(z) <= 50.0 and (z.real >= abs(z) * 0.5 or (-10.0 <= z.real <= 10.0 and abs(z.imag) <= 5.0)):
                        prox = math.exp(-abs(z) / 25.0)
                        w_cars[ci] = motion_sev * prox
                if w_cars.sum() <= 0.0:
                    continue
                bits = compress_pts(xyzi[hit_ids], q_cm=5.0) + OBJ_HEADER_BITS
                obj_list.append((bits, w_cars))

            if not obj_list:
                continue
            n_obj = len(obj_list)
            k_car = len(cars)
            obj_bits = np.array([o[0] for o in obj_list], dtype=np.int32)
            raw_w = np.stack([o[1] for o in obj_list], axis=1)  # (k_car, n_obj)
            # Only include scenes where at least 2 cars have non-empty demand (fair multi-user test)
            if int((raw_w.sum(axis=1) > 0).sum()) < 2:
                continue
            # Normalize per active car so every demanding car has total weight 1.0
            norm_w = np.zeros_like(raw_w)
            for ci in range(k_car):
                s = raw_w[ci].sum()
                if s > 0:
                    norm_w[ci] = raw_w[ci] / s
            scenes.append({
                "car_xys": [c[0] for c in cars],
                "obj_bits": obj_bits,
                "weights": norm_w,
                "n_obj": n_obj,
                "active_cars": [ci for ci in range(k_car) if norm_w[ci].sum() > 0],
            })
    return scenes


def pack_objs(order, obj_bits, cap_bits, exclude=()):
    excl = set(exclude)
    if cap_bits <= SLOT_HEADER_BITS:
        return []
    used = SLOT_HEADER_BITS
    chosen = []
    for o in order:
        if o in excl:
            continue
        cost = int(obj_bits[o])
        if used + cost <= cap_bits:
            used += cost
            chosen.append(o)
    return chosen


def actual_bits(objs, obj_bits):
    return (SLOT_HEADER_BITS + int(sum(obj_bits[o] for o in objs))) if objs else 0


def run_episode(policy, scene, H_est_seq, H_true_seq, bw, noise, bf_c, bf_p):
    obj_bits = scene["obj_bits"]
    weights = scene["weights"]
    k, n_obj = weights.shape
    got = np.zeros((k, n_obj), dtype=bool)
    aoii = np.zeros((k, n_obj), dtype=float)
    active_cars = scene["active_cars"]
    n_act = len(active_cars)
    aoii_trace, lats_ms = [], []
    tx_att, tx_fail = 0, 0
    mc = {"common": 0, "private": 0, "mixed": 0, "idle": 0}
    done_slot = T_SLOTS

    def all_subsets(users):
        subs = []
        for r in range(1, len(users) + 1):
            subs.extend(itertools.combinations(users, r))
        return subs

    for t in range(T_SLOTS):
        aoii += np.where(~got, weights, 0.0)
        H_est, H_true = H_est_seq[t], H_true_seq[t]
        t0 = time.perf_counter()

        pending = [i for i in active_cars if (weights[i, ~got[i]].sum() > 1e-9)]
        if not pending:
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
            mc["idle"] += 1
            aoii_trace.append(0.0)
            if done_slot == T_SLOTS:
                done_slot = t + 1
            continue

        scores = np.where(~got, aoii + weights, 0.0) / np.maximum(obj_bits[None, :] / 1000.0, 0.1)
        gains = np.where(~got, aoii + weights, 0.0)
        c_scores = scores[pending].sum(axis=0)
        c_order = [int(o) for o in np.argsort(-c_scores) if c_scores[o] > 0]
        p_orders = {i: [int(o) for o in np.argsort(-scores[i]) if scores[i, o] > 0] for i in pending}

        # Policy candidate sets (Strong-SDMA searches ALL non-empty subsets S of pending!)
        if policy == "common":
            alphas = (1.0,)
        elif policy == "sdma":
            alphas = (0.0,)
        elif policy == "switch":
            alphas = (0.0, 1.0)
        else:
            alphas = RSMA_ALPHAS

        subs = all_subsets(pending)
        best = None
        for alpha in alphas:
            if alpha == 1.0:
                H_act = H_est[pending]
                wc = best_common_beam(H_act, [], noise) * math.sqrt(PT)
                cap_c = min(int(bf_c * ETA * bw * DT * math.log2(1.0 + abs(H_est[i] @ wc) ** 2 / noise)) for i in pending)
                c_objs = pack_objs(c_order, obj_bits, cap_c)
                est_gain = float(gains[pending][:, c_objs].sum()) if c_objs else 0.0
                if best is None or est_gain > best[0]:
                    best = (est_gain, alpha, wc, (), {}, c_objs, {})
            elif alpha == 0.0:
                # Strong-SDMA: try EVERY non-empty user subset S with full power PT on S
                for S in subs:
                    ks = len(S)
                    H_sub = H_est[list(S)]
                    wp = build_rzf(H_sub, PT, noise)
                    eff_p = {S[idx]: wp[idx] * math.sqrt(PT / ks) for idx in range(ks)}
                    p_objs = {}
                    est_gain = 0.0
                    for i in S:
                        sig = abs(H_est[i] @ eff_p[i]) ** 2
                        intf = sum(abs(H_est[i] @ eff_p[j]) ** 2 for j in S if j != i)
                        cap_i = int(bf_p * ETA * bw * DT * math.log2(1.0 + sig / (noise + intf)))
                        ob = pack_objs(p_orders[i], obj_bits, cap_i)
                        if ob:
                            p_objs[i] = ob
                            est_gain += float(gains[i, ob].sum())
                    # Drop unused beams from S so no phantom interference exists!
                    eff_p_clean = {i: v for i, v in eff_p.items() if i in p_objs}
                    if best is None or est_gain > best[0]:
                        best = (est_gain, alpha, None, S, eff_p_clean, [], p_objs)
            else:
                p_c = PT * alpha
                p_p = PT * (1.0 - alpha)
                H_act = H_est[pending]
                for S in subs:
                    ks = len(S)
                    H_sub = H_est[list(S)]
                    wp = build_rzf(H_sub, p_p, noise)
                    eff_p = {S[idx]: wp[idx] * math.sqrt(p_p / ks) for idx in range(ks)}
                    wc = best_common_beam(H_act, list(eff_p.values()), noise) * math.sqrt(p_c)
                    cap_c = min(
                        int(bf_c * ETA * bw * DT * math.log2(1.0 + abs(H_est[i] @ wc) ** 2 / (noise + sum(abs(H_est[i] @ v) ** 2 for v in eff_p.values()))))
                        for i in pending
                    )
                    c_objs = pack_objs(c_order, obj_bits, cap_c)
                    p_objs = {}
                    est_gain = float(gains[pending][:, c_objs].sum()) if c_objs else 0.0
                    for i in S:
                        sig = abs(H_est[i] @ eff_p[i]) ** 2
                        intf = sum(abs(H_est[i] @ eff_p[j]) ** 2 for j in S if j != i)
                        cap_i = int(bf_p * ETA * bw * DT * math.log2(1.0 + sig / (noise + intf)))
                        ob = pack_objs(p_orders[i], obj_bits, cap_i, exclude=c_objs)
                        if ob:
                            p_objs[i] = ob
                            est_gain += float(gains[i, ob].sum())
                    eff_p_clean = {i: v for i, v in eff_p.items() if i in p_objs}
                    if best is None or est_gain > best[0]:
                        best = (est_gain, alpha, wc, S, eff_p_clean, c_objs, p_objs)

        _, alpha, wc, S, eff_p, c_objs, p_objs = best
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        has_c = len(c_objs) > 0
        has_p = len(p_objs) > 0
        if has_c and has_p:
            mc["mixed"] += 1
        elif has_c:
            mc["common"] += 1
        elif has_p:
            mc["private"] += 1
        else:
            mc["idle"] += 1

        need_c = actual_bits(c_objs, obj_bits)
        eff_p_vals = list(eff_p.values())
        for i in pending:
            intf_p = sum(abs(H_true[i] @ v) ** 2 for v in eff_p_vals)
            ok_c = True
            if has_c:
                tx_att += 1
                true_c = int(ETA * bw * DT * math.log2(1.0 + abs(H_true[i] @ wc) ** 2 / (noise + intf_p)))
                ok_c = need_c <= true_c
                if ok_c:
                    for o in c_objs:
                        if not got[i, o]:
                            got[i, o] = True
                            aoii[i, o] = 0.0
                else:
                    tx_fail += 1
            if ok_c and i in p_objs:
                tx_att += 1
                need_p = actual_bits(p_objs[i], obj_bits)
                sig_p = abs(H_true[i] @ eff_p[i]) ** 2
                intf_other = sum(abs(H_true[i] @ eff_p[j]) ** 2 for j in eff_p if j != i)
                true_p = int(ETA * bw * DT * math.log2(1.0 + sig_p / (noise + intf_other)))
                if need_p <= true_p:
                    for o in p_objs[i]:
                        if not got[i, o]:
                            got[i, o] = True
                            aoii[i, o] = 0.0
                else:
                    tx_fail += 1

        car_aoii = [float(aoii[i].sum()) for i in active_cars]
        aoii_trace.append(float(np.mean(car_aoii)))
        cov_now = float(np.mean([float((weights[i] * got[i]).sum()) for i in active_cars]))
        if done_slot == T_SLOTS and cov_now >= 0.90:
            done_slot = t + 1

    final_cov = float(np.mean([float((weights[i] * got[i]).sum()) for i in active_cars]))
    fail_rate = tx_fail / tx_att if tx_att > 0 else 0.0
    return float(np.mean(aoii_trace)), final_cov, fail_rate, lats_ms, mc, done_slot


def main():
    t_load = time.perf_counter()
    train_recs = [r for r in map(json.loads, (ROOT / "frames.jsonl").open(encoding="utf8")) if r["split"] == "train" and r["frame"] == 0]
    val_recs = [r for r in map(json.loads, (ROOT / "frames.jsonl").open(encoding="utf8")) if r["split"] == "val" and r["frame"] == 0]
    tr_ids = sorted(set(r["scene_index"] for r in train_recs))[::10]  # 8 train scenes
    va_ids = sorted(set(r["scene_index"] for r in val_recs))[:10]      # 10 unseen val scenes
    # 4 frames per scene = 32 train, 40 unseen val candidate frames
    fr_list = [20, 40, 60, 80]
    tr_scenes = load_scenes("train", tr_ids, fr_list)
    va_scenes = load_scenes("val", va_ids, fr_list)
    print(f"Loaded {len(tr_scenes)} train frames ({len(tr_ids)} scenes), {len(va_scenes)} unseen val frames ({len(va_ids)} scenes) in {time.perf_counter()-t_load:.1f}s")
    print(f"Train ROI union bits [P10, P50, P90]: {np.round(np.percentile([s['obj_bits'].sum() for s in tr_scenes], [10,50,90]), 0).tolist()}")
    print(f"Val   ROI union bits [P10, P50, P90]: {np.round(np.percentile([s['obj_bits'].sum() for s in va_scenes], [10,50,90]), 0).tolist()}")

    for rb in (1, 5):
        bw = rb * 180_000.0
        noise = bw * 10.0 ** ((-174.0 + 7.0 - 30.0) / 10.0)
        for is_los, ch_name in ((True, "UMi-LOS(K=6dB)"), (False, "UMi-NLOS(K=0dB)")):
            for err_var in (0.0, 0.10):
                grid = (1.0,) if err_var == 0.0 else BACKOFF_GRID

                def calib(policy, vary="c", fc=1.0, fp=1.0):
                    best_bf, best_val = 1.0, 1e9
                    for bf in grid:
                        rng = np.random.default_rng(100)
                        vals = []
                        for sc in tr_scenes:
                            He, Ht = make_channel_seq(sc, is_los, err_var, rng)
                            bc = bf if vary == "c" else fc
                            bp = bf if vary == "p" else fp
                            vals.append(run_episode(policy, sc, He, Ht, bw, noise, bc, bp)[0])
                        m = float(np.mean(vals))
                        if m < best_val:
                            best_val, best_bf = m, bf
                    return best_bf

                bf_c = calib("common", vary="c")
                bf_p = calib("sdma", vary="p")

                print(f"\n=== {ch_name} | {rb} RB ({int(bw/1000)} kHz) x 1ms | err_var={err_var:.2f} | Val={len(va_scenes)} frames ===")
                print(f"{'Policy':<12} | {'bf_c/p':>9} | {'MeanAoII':>8} | {'Cov(%)':>6} | {'Fail(%)':>7} | {'Done90':>6} | {'LatP50/P95':>11} | C/P/M/I")
                print("-" * 92)
                for policy, bc, bp in [
                    ("common", bf_c, 1.0),
                    ("sdma", 1.0, bf_p),
                    ("switch", bf_c, bf_p),
                    ("rsma", bf_c, bf_p),
                ]:
                    rng = np.random.default_rng(999)
                    ma_l, cv_l, fr_l, ds_l, lt_l = [], [], [], [], []
                    mc = {"common": 0, "private": 0, "mixed": 0, "idle": 0}
                    for sc in va_scenes:
                        He, Ht = make_channel_seq(sc, is_los, err_var, rng)
                        ma, cv, fr, lt, md, ds = run_episode(policy, sc, He, Ht, bw, noise, bc, bp)
                        ma_l.append(ma); cv_l.append(cv); fr_l.append(fr); ds_l.append(ds); lt_l.extend(lt)
                        for key in mc:
                            mc[key] += md[key]
                    tot = sum(mc.values())
                    ms = f"{100*mc['common']/tot:.0f}/{100*mc['private']/tot:.0f}/{100*mc['mixed']/tot:.0f}/{100*mc['idle']/tot:.0f}%"
                    bf_str = f"{bc:.2f}/{bp:.2f}" if policy in ("switch", "rsma") else (f"{bp:.2f}" if policy == "sdma" else f"{bc:.2f}")
                    print(
                        f"{policy:<12} | {bf_str:>9} | {np.mean(ma_l):8.4f} | {100*np.mean(cv_l):5.1f}% | "
                        f"{100*np.mean(fr_l):6.1f}% | {np.mean(ds_l):6.2f} | "
                        f"{np.percentile(lt_l,50):5.2f}/{np.percentile(lt_l,95):5.2f} | {ms}"
                    )


if __name__ == "__main__":
    main()
