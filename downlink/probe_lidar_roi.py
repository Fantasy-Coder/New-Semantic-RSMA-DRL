"""Read-only probe: real V2X-Sim 3D LiDAR ROI payload & multi-car overlap.
Run from project root: python -B -m downlink.probe_lidar_roi
Reuses exact coordinate/LiDAR helpers from downlink.probe_updates.
"""
import collections
import itertools
import json
import math
import zipfile
import zlib

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from downlink.data_access import ROOT, read_lidar
from downlink.geometry import sensor_pose


def rot(q):
    return Rotation.from_quat([*q[1:], q[0]]).as_matrix()


def ang(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def linked(x, y):
    return x[4] == y[2] and y[3] == x[2]


def compress_pts(pts_xyz_i, q_cm=5.0):
    """Quantize XYZ to q_cm int16 and intensity to uint8, return zlib(9) bits."""
    if len(pts_xyz_i) == 0:
        return 0
    xyz_q = np.clip(np.round(pts_xyz_i[:, :3] * (100.0 / q_cm)), -32768, 32767).astype("<i2")
    inten = np.clip(np.round(pts_xyz_i[:, 3] * 255.0), 0, 255).astype("u1")
    buf = xyz_q.tobytes() + inten.tobytes()
    return len(zlib.compress(buf, level=9)) * 8


def pct(a):
    return np.round(np.percentile(a, [10, 50, 90], axis=0), 1).tolist()


def main():
    frames_all = [r for r in map(json.loads, (ROOT / "frames.jsonl").open(encoding="utf8")) if r["split"] == "train"]
    scene_ids = sorted(set(r["scene_index"] for r in frames_all))[::10]  # 8 train scenes
    # Keep consecutive pairs (t-1, t) at every 10th frame to measure CV trigger realistically
    target_frames = set(range(10, 100, 10)) | set(range(9, 99, 10))
    frames = [r for r in frames_all if r["scene_index"] in scene_ids and r["frame"] in target_frames]

    by = {r["sample_token"].encode(): [] for r in frames}
    counts = collections.Counter()
    with zipfile.ZipFile(ROOT / "v2.0.zip") as z:
        cats = {e["token"]: e["name"] for e in json.loads(z.read("v2.0/category.json"))}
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
    print(f"Scenes: {scene_ids} | Bad instances excluded: {len(bad)}")

    index = json.loads((ROOT / "lidar-index.json").read_text())
    by_scene = collections.defaultdict(dict)
    for row in frames:
        by_scene[row["scene_index"]][row["frame"]] = row

    full_bits_l, dyn_bits_l, chg_bits_l, union_bits_l = [], [], [], []
    car_bits_l, full_pts_l, dyn_pts_l, chg_pts_l = [], [], [], []
    jacc_l = []
    # Also compute realistic per-object point counts
    obj_pts_l = []

    for sc in scene_ids:
        for fr in range(10, 100, 10):
            r_prev = by_scene[sc].get(fr - 1)
            r_cur = by_scene[sc].get(fr)
            if not r_prev or not r_cur:
                continue

            # Parse prev objects (positions & yaw only for CV speed check)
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

            # Parse current RSU LiDAR point cloud
            s0 = r_cur["sensors"]["0"]
            T = sensor_pose(s0)
            raw = np.frombuffer(read_lidar(index, s0["file"]), dtype="<f4").reshape(-1, 5)
            xyzi = raw[:, :4]
            # Filter to 70 m horizontal range
            d_xy = np.linalg.norm(xyzi[:, :2], axis=1)
            xyzi_70 = xyzi[d_xy <= 70.0]
            full_pts_l.append(len(xyzi_70))
            full_bits_l.append(compress_pts(xyzi_70, q_cm=5.0))

            tree = cKDTree(xyzi_70[:, :3])
            dyn_mask = np.zeros(len(xyzi_70), dtype=bool)
            chg_mask = np.zeros(len(xyzi_70), dtype=bool)
            obj_info = {}  # k -> (rel_pos, point_indices, is_changed)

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
                pts_loc = (xyzi_70[cand_ids, :3] - center) @ (T[:3, :3].T @ R)
                hit_loc = np.all(np.abs(pts_loc) <= dims, axis=1)
                if not hit_loc.any():
                    continue
                hit_ids = np.asarray(cand_ids, dtype=np.int32)[hit_loc]
                obj_pts_l.append(len(hit_ids))
                dyn_mask[hit_ids] = True

                rel_pos = complex(*(pos[:2] - T[:2, 3]))
                yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
                # Trigger: moved > 0.25m in 200ms OR rotated > 5 deg OR new/unlinked object
                if k in prev_objs and linked(prev_objs[k], (rel_pos, yaw, a["token"], a["prev"], a["next"])):
                    dp = abs(rel_pos - prev_objs[k][0])
                    dy = ang(yaw, prev_objs[k][1])
                    is_chg = (dp > 0.25) or (dy > 5.0)
                else:
                    is_chg = True
                if is_chg:
                    chg_mask[hit_ids] = True
                obj_info[k] = (rel_pos, hit_ids, is_chg)

            dyn_pts_l.append(int(dyn_mask.sum()))
            chg_pts_l.append(int(chg_mask.sum()))
            dyn_bits_l.append(compress_pts(xyzi_70[dyn_mask], q_cm=5.0))
            chg_bits_l.append(compress_pts(xyzi_70[chg_mask], q_cm=5.0))

            # Receiver-relevant dynamic ROI (all moving/changed objects inside each car's forward/side zone)
            cars = []
            for i, obs in r_cur["sensors"].items():
                if i == "0":
                    continue
                o = sensor_pose(obs)
                cars.append((complex(*(o[:2, 3] - T[:2, 3])), complex(*o[:2, 0])))

            union_mask = np.zeros(len(xyzi_70), dtype=bool)
            car_obj_sets = []
            for p_car, h_car in cars:
                c_mask = np.zeros(len(xyzi_70), dtype=bool)
                c_set = set()
                for k, (rel_pos, hit_ids, is_chg) in obj_info.items():
                    if not is_chg:
                        continue
                    z = (rel_pos - p_car) * h_car.conjugate()
                    if 2.5 < abs(z) <= 50.0 and (z.real >= abs(z) * 0.5 or (-10.0 <= z.real <= 10.0 and abs(z.imag) <= 5.0)):
                        c_mask[hit_ids] = True
                        union_mask[hit_ids] = True
                        c_set.add(k)
                car_bits_l.append(compress_pts(xyzi_70[c_mask], q_cm=5.0))
                car_obj_sets.append(c_set)
            union_bits_l.append(compress_pts(xyzi_70[union_mask], q_cm=5.0))
            for a, b in itertools.combinations(car_obj_sets, 2):
                if a | b:
                    jacc_l.append(len(a & b) / len(a | b))

    n = len(full_bits_l)
    print(f"\nSampled {n} frames across {len(scene_ids)} train scenes (70 m RSU LiDAR, 5 cm int16 XYZ + uint8 I, zlib-9)")
    print(f"Points/frame   [P10, P50, P90]: full={pct(full_pts_l)}, dyn={pct(dyn_pts_l)}, changed={pct(chg_pts_l)}")
    print(f"Points/object  [P10, P50, P90]: {pct(obj_pts_l)} (mean={np.mean(obj_pts_l):.1f})")
    print(f"Bits/frame     [P10, P50, P90]:")
    print(f"  Full 70m LiDAR      : {pct(full_bits_l)}  (mean={np.mean(full_bits_l)/1000:.1f} kbit)")
    print(f"  Dynamic-only LiDAR  : {pct(dyn_bits_l)}  (mean={np.mean(dyn_bits_l)/1000:.1f} kbit, {(1 - np.mean(dyn_bits_l)/np.mean(full_bits_l))*100:.1f}% saved)")
    print(f"  Changed-only LiDAR  : {pct(chg_bits_l)}  (mean={np.mean(chg_bits_l)/1000:.1f} kbit, {(1 - np.mean(chg_bits_l)/np.mean(full_bits_l))*100:.1f}% saved)")
    print(f"  Multi-car ROI union : {pct(union_bits_l)}  (mean={np.mean(union_bits_l)/1000:.1f} kbit, {(1 - np.mean(union_bits_l)/np.mean(full_bits_l))*100:.1f}% saved)")
    print(f"  Per-car ROI demand  : {pct(car_bits_l)}  (mean={np.mean(car_bits_l)/1000:.1f} kbit)")
    print(f"  Pairwise Jaccard    : {np.round(np.percentile(jacc_l, [10,50,90]), 3).tolist()} (mean={np.mean(jacc_l):.3f})")

    # Realistic 5G NR slot reference (NLOS ~1813 bit per 1 RB x 1 ms)
    for name, val in [("Full 70m", np.median(full_bits_l)), ("Dyn-only", np.median(dyn_bits_l)), ("Changed", np.median(chg_bits_l)), ("ROI-union", np.median(union_bits_l))]:
        print(f"  Median {name:<9} ({val/1000:6.1f} kbit): ~{val/1813:5.1f} ms @ 1 RB | ~{val/(1813*5):4.1f} ms @ 5 RB | ~{val/(1813*10):4.1f} ms @ 10 RB | ~{val/(1813*20):4.1f} ms @ 20 RB")


if __name__ == "__main__":
    main()
