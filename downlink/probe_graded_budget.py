"""Leave-one-scene-out CPU probe for graded semantic transmission (0=skip, 1=box, 2=hull):
  1. Verifies BEV orientation on scene 0 (8 flip/transpose/rot90 candidates).
  2. Evaluates fixed per-car bit budgets {500, 1000, 2000, 4000} bit/frame comparing:
     Local Only | Box-by-dist | Hull-by-dist | ExtraTrees (dIoU/dbits) | Oracle (dIoU/dbits)
     plus unbudgeted All-Box and All-Hull references.
  3. Audits whether negative dIoU pairs cluster on sparse RSU point clouds.
  4. Computes multi-car deduplicated true downlink total bits per frame & Jaccard overlap.

Run from project root: python -B -m downlink.probe_graded_budget
"""
import collections
import io
import itertools
import json
import math
import zipfile

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesRegressor

from downlink.data_access import ROOT, read_lidar
from downlink.geometry import sensor_pose

EVAL_SCENES = [15, 26, 39, 49, 59, 72, 86]
CHECK_SCENE = 0
FRAME_LIST = [10, 30, 50, 70, 90]
GRID_SPAN = 64.0
CELL = 0.25
SIDE = int(GRID_SPAN / CELL)  # 256
R_MIN, R_MAX = 3.0, 30.0
BOX_BITS = 12 * 8  # 12 bytes = 96 bit (id, cx, cy, w, h, yaw)
BUDGETS = (500, 1000, 2000, 4000)


def rot(q):
    return Rotation.from_quat([*q[1:], q[0]]).as_matrix()


def hull_bits(pts2d, q_cm=5.0):
    """2D convex hull quantized to q_cm int16 + 16b object id + 8b vertex count."""
    n = len(pts2d)
    if n == 0:
        return 0
    if n < 3:
        return 16 + 8 + n * 32
    # Quantized int16 x,y relative to hull centroid (16b each per vertex + 32b centroid)
    return 16 + 8 + 32 + n * 32


def hull_pts_2d(pts2d):
    if len(pts2d) < 3:
        return pts2d
    try:
        h = ConvexHull(pts2d)
        return pts2d[h.vertices]
    except Exception:
        return pts2d


def quant_pts_2d(pts2d, q_cm=5.0):
    if len(pts2d) == 0:
        return pts2d
    step = q_cm / 100.0
    return np.round(pts2d / step) * step


def fit_mbr(pts2d):
    """Return 4 corners (4,2) and (cx,cy,w,h,yaw) of minimum-area bounding rectangle."""
    n = len(pts2d)
    if n == 0:
        return None
    if n == 1:
        c = pts2d[0]
        half = np.array([0.25, 0.25])
        corners = np.array([[c[0]-half[0], c[1]-half[1]], [c[0]+half[0], c[1]-half[1]],
                            [c[0]+half[0], c[1]+half[1]], [c[0]-half[0], c[1]+half[1]]])
        return corners, (float(c[0]), float(c[1]), 0.5, 0.5, 0.0)
    if n == 2:
        p0, p1 = pts2d[0], pts2d[1]
        v = p1 - p0
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            return fit_mbr(pts2d[:1])
        u = v / L
        w_vec = np.array([-u[1], u[0]]) * 0.25
        corners = np.array([p0 - w_vec, p1 - w_vec, p1 + w_vec, p0 + w_vec])
        c = 0.5 * (p0 + p1)
        return corners, (float(c[0]), float(c[1]), max(L, 0.5), 0.5, math.atan2(u[1], u[0]))
    hp = hull_pts_2d(pts2d)
    if len(hp) < 3:
        return fit_mbr(hp)
    best_area = 1e18
    best = None
    m = len(hp)
    for i in range(m):
        e = hp[(i + 1) % m] - hp[i]
        norm = float(np.linalg.norm(e))
        if norm < 1e-9:
            continue
        ux, uy = e[0] / norm, e[1] / norm
        R = np.array([[ux, uy], [-uy, ux]])
        proj = hp @ R.T
        mn = proj.min(axis=0)
        mx = proj.max(axis=0)
        dx, dy = float(mx[0] - mn[0]), float(mx[1] - mn[1])
        dx = max(dx, 0.25)
        dy = max(dy, 0.25)
        area = dx * dy
        if area < best_area:
            best_area = area
            mid = 0.5 * (mn + mx)
            h_ext = 0.5 * np.array([dx, dy])
            rect_loc = np.array([
                [mid[0] - h_ext[0], mid[1] - h_ext[1]],
                [mid[0] + h_ext[0], mid[1] - h_ext[1]],
                [mid[0] + h_ext[0], mid[1] + h_ext[1]],
                [mid[0] - h_ext[0], mid[1] + h_ext[1]],
            ])
            corners = rect_loc @ R
            center = mid @ R
            best = (corners, (float(center[0]), float(center[1]), dx, dy, math.atan2(uy, ux)))
    return best


def rect_to_mask(corners, yy_flat, xx_flat):
    """Rasterize a convex quad (4,2) in ego sensor coordinates onto (SIDE, SIDE)."""
    if corners is None:
        return None
    mn = corners.min(axis=0)
    mx = corners.max(axis=0)
    # Bounding box in grid indices matching centers(): x in [-32,32] decreasing col, y in [-32,32] increasing row
    c0 = max(0, int(math.floor((32.0 - mx[0]) / CELL)))
    c1 = min(SIDE, int(math.ceil((32.0 - mn[0]) / CELL)) + 1)
    r0 = max(0, int(math.floor((mn[1] + 32.0) / CELL)))
    r1 = min(SIDE, int(math.ceil((mx[1] + 32.0) / CELL)) + 1)
    if c0 >= c1 or r0 >= r1:
        return None
    xs = 32.0 - (np.arange(c0, c1) + 0.5) * CELL
    ys = -32.0 + (np.arange(r0, r1) + 0.5) * CELL
    gx, gy = np.meshgrid(xs, ys)
    inside = np.ones(gx.shape, dtype=bool)
    for i in range(4):
        a = corners[i]
        b = corners[(i + 1) % 4]
        cross = (b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])
        inside &= (cross >= -1e-6)
    return (r0, r1, c0, c1, inside)


def eval_iou_mask(pred_bool, gt_bool, roi_mask):
    p = pred_bool & roi_mask
    g = gt_bool & roi_mask
    inter = int((p & g).sum())
    union = int((p | g).sum())
    gs = int(g.sum())
    iou = inter / union if union > 0 else 1.0
    rec = inter / gs if gs > 0 else 1.0
    return iou, rec, inter, union


def bev_orient_fn(idx):
    def fn(arr):
        a = np.rot90(arr, idx % 4)
        return np.fliplr(a) if idx >= 4 else a
    return fn


def load_annotations_for_tokens(tokens):
    by = {t.encode(): [] for t in tokens}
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
    return by, bad


def main():
    all_target_scenes = [CHECK_SCENE] + EVAL_SCENES
    frames = [
        r for r in map(json.loads, (ROOT / "frames.jsonl").open(encoding="utf8"))
        if r["split"] == "train" and r["scene_index"] in all_target_scenes and r["frame"] in FRAME_LIST
    ]
    by_tok, bad = load_annotations_for_tokens([r["sample_token"] for r in frames])
    index = json.loads((ROOT / "lidar-index.json").read_text())
    z_bev = zipfile.ZipFile(ROOT / "bev.zip", "r")

    # Precompute ego ROI mask (3-30 m)
    ax = (np.arange(SIDE) + 0.5) * CELL - 32.0
    gx, gy = np.meshgrid(-ax, ax, indexing="xy")
    r_ego = np.hypot(gx, gy)
    roi_mask = (r_ego >= R_MIN) & (r_ego <= R_MAX)

    # 1. Verify BEV orientation on CHECK_SCENE
    best_ori, best_score = 0, -1.0
    check_frames = [r for r in frames if r["scene_index"] == CHECK_SCENE]
    ori_scores = [0.0] * 8
    ori_cnt = 0
    for rec in check_frames[:3]:
        s0 = rec["sensors"]["0"]
        T0 = sensor_pose(s0)
        for cid, cs in rec["sensors"].items():
            if cid == "0":
                continue
            Tc = sensor_pose(cs)
            gt_raw = np.load(io.BytesIO(z_bev.read(rec["offline_labels"][cid])))["arr_0"] == 10
            # Build gt box mask in car sensor frame
            box_mask = np.zeros((SIDE, SIDE), dtype=bool)
            for a in by_tok[rec["sample_token"].encode()]:
                if a["instance_token"] in bad:
                    continue
                pos = np.array(a["translation"])
                cl = (pos - Tc[:3, 3]) @ Tc[:3, :3]
                if math.hypot(cl[0], cl[1]) > 35.0:
                    continue
                R = rot(a["rotation"])
                Rl = Tc[:3, :3].T @ R
                hw, hl = a["size"][0] / 2.0, a["size"][1] / 2.0
                loc = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
                corners = loc @ Rl[:2, :2].T + cl[:2]
                m = rect_to_mask(corners, None, None)
                if m:
                    r0, r1, c0, c1, ins = m
                    box_mask[r0:r1, c0:c1] |= ins
            for oi in range(8):
                gt = bev_orient_fn(oi)(gt_raw)
                iou, _, _, _ = eval_iou_mask(box_mask, gt, roi_mask)
                ori_scores[oi] += iou
            ori_cnt += 1
    ori_scores = [s / max(ori_cnt, 1) for s in ori_scores]
    best_ori = int(np.argmax(ori_scores))
    print(f"BEV orientation check (scene {CHECK_SCENE}, {ori_cnt} car-frames): best_idx={best_ori}, IoU={ori_scores[best_ori]*100:.2f}% (all={[round(x*100,1) for x in ori_scores]})")
    orient = bev_orient_fn(best_ori)

    # 2. Extract per-(scene, frame, car, obj) masks and features for EVAL_SCENES
    samples = []  # each sample = one (scene, frame, car) with list of obj dicts
    frame_groups = collections.defaultdict(list)  # (scene, frame) -> list of sample indices
    pair_audit = []

    for rec in frames:
        sc = rec["scene_index"]
        if sc not in EVAL_SCENES:
            continue
        fr = rec["frame"]
        s0 = rec["sensors"]["0"]
        T0 = sensor_pose(s0)
        raw0 = np.frombuffer(read_lidar(index, s0["file"]), dtype="<f4").reshape(-1, 5)[:, :3]
        xyz0 = raw0[np.linalg.norm(raw0[:, :2], axis=1) <= 70.0]
        tree0 = cKDTree(xyz0)

        # RSU observed objects
        rsu_objs = {}
        for a in by_tok[rec["sample_token"].encode()]:
            k = a["instance_token"]
            if k in bad:
                continue
            pos = np.array(a["translation"])
            if np.linalg.norm(pos[:2] - T0[:2, 3]) > 70.0:
                continue
            center = (pos - T0[:3, 3]) @ T0[:3, :3]
            dims = np.array(a["size"])[[1, 0, 2]] / 2.0
            cids = tree0.query_ball_point(center, float(np.linalg.norm(dims)))
            if not cids:
                continue
            R = rot(a["rotation"])
            pts_loc = (xyz0[cids] - center) @ (T0[:3, :3].T @ R)
            hit = np.all(np.abs(pts_loc) <= dims, axis=1)
            if not hit.any():
                continue
            # Store matched RSU points in world frame (for transforming into any car frame)
            pts_rsu = xyz0[np.asarray(cids)[hit]]
            pts_world = pts_rsu @ T0[:3, :3].T + T0[:3, 3]
            rsu_objs[k] = {
                "pos": pos,
                "R": R,
                "dims": dims,
                "pts_world": pts_world,
                "n_rsu": len(pts_rsu),
                "d_rsu": float(np.linalg.norm(pos[:2] - T0[:2, 3])),
            }

        for cid, cs in sorted(rec["sensors"].items()):
            if cid == "0":
                continue
            Tc = sensor_pose(cs)
            gt_mask = orient(np.load(io.BytesIO(z_bev.read(rec["offline_labels"][cid])))["arr_0"] == 10)
            raw_c = np.frombuffer(read_lidar(index, cs["file"]), dtype="<f4").reshape(-1, 5)[:, :3]
            xyz_c = raw_c[np.linalg.norm(raw_c[:, :2], axis=1) <= 35.0]
            tree_c = cKDTree(xyz_c)

            # Build per-object representations in ego car frame
            local_base = np.zeros((SIDE, SIDE), dtype=bool)
            objs_data = []
            for k, ro in rsu_objs.items():
                cl = (ro["pos"] - Tc[:3, 3]) @ Tc[:3, :3]
                d_car = float(math.hypot(cl[0], cl[1]))
                if d_car < R_MIN or d_car > R_MAX + 2.5:
                    continue
                # Car's own points inside this object box
                cids_c = tree_c.query_ball_point(cl, float(np.linalg.norm(ro["dims"])))
                pts_car_2d = np.zeros((0, 2))
                if cids_c:
                    pl_c = (xyz_c[cids_c] - cl) @ (Tc[:3, :3].T @ ro["R"])
                    hc = np.all(np.abs(pl_c) <= ro["dims"], axis=1)
                    if hc.any():
                        pts_car_2d = xyz_c[np.asarray(cids_c)[hc], :2]
                # RSU points transformed into car frame
                pts_rsu_car = ((ro["pts_world"] - Tc[:3, 3]) @ Tc[:3, :3])[:, :2]
                # Representation 0: local only
                m0 = rect_to_mask(fit_mbr(pts_car_2d)[0], None, None) if len(pts_car_2d) > 0 else None
                if m0 is not None:
                    r0, r1, c0, c1, ins = m0
                    local_base[r0:r1, c0:c1] |= ins
                # Representation 1: compact box (RSU MBR corners)
                mbr_r = fit_mbr(pts_rsu_car)
                box_w, box_h = mbr_r[1][2], mbr_r[1][3]
                pts_box_merge = np.vstack([pts_car_2d, mbr_r[0]]) if len(pts_car_2d) > 0 else mbr_r[0]
                m1 = rect_to_mask(fit_mbr(pts_box_merge)[0], None, None)
                # Representation 2: quantized 2D convex hull of RSU points
                hp = quant_pts_2d(hull_pts_2d(pts_rsu_car), q_cm=5.0)
                hb = hull_bits(hp)
                pts_hull_merge = np.vstack([pts_car_2d, hp]) if len(pts_car_2d) > 0 else hp
                m2 = rect_to_mask(fit_mbr(pts_hull_merge)[0], None, None)
                objs_data.append({
                    "id": k,
                    "n_car": len(pts_car_2d),
                    "n_rsu": ro["n_rsu"],
                    "box_w": box_w,
                    "box_h": box_h,
                    "n_hull": len(hp),
                    "d_car": d_car,
                    "d_rsu": ro["d_rsu"],
                    "hull_bits": hb,
                    "m0": m0,
                    "m1": m1,
                    "m2": m2,
                })

            if not objs_data:
                continue

            # Precompute exact marginal dIoU (relative to all-box baseline AND to local-only baseline)
            def render_choice(choices):
                # Start with any local-only detections not in objs_data (already 0 since we track all rsu_objs in range)
                canvas = np.zeros((SIDE, SIDE), dtype=bool)
                for od, ch in zip(objs_data, choices):
                    m = od["m0"] if ch == 0 else (od["m1"] if ch == 1 else od["m2"])
                    if m is not None:
                        r0, r1, c0, c1, ins = m
                        canvas[r0:r1, c0:c1] |= ins
                return canvas

            iou_local = eval_iou_mask(render_choice([0] * len(objs_data)), gt_mask, roi_mask)[0]
            iou_allbox = eval_iou_mask(render_choice([1] * len(objs_data)), gt_mask, roi_mask)[0]
            iou_allhull = eval_iou_mask(render_choice([2] * len(objs_data)), gt_mask, roi_mask)[0]

            # Exact single-object marginal gain for features/targets (fast isolated update vs all-box)
            for idx, od in enumerate(objs_data):
                c_skip = [1] * len(objs_data); c_skip[idx] = 0
                c_box = [1] * len(objs_data)
                c_hull = [1] * len(objs_data); c_hull[idx] = 2
                i0 = eval_iou_mask(render_choice(c_skip), gt_mask, roi_mask)[0]
                i1 = iou_allbox
                i2 = eval_iou_mask(render_choice(c_hull), gt_mask, roi_mask)[0]
                od["d01"] = i1 - i0
                od["d12"] = i2 - i1
                pair_audit.append((od["n_rsu"], od["n_car"], od["d01"], od["d12"]))

            s_idx = len(samples)
            samples.append({
                "scene": sc,
                "frame": fr,
                "car": cid,
                "gt": gt_mask,
                "objs": objs_data,
                "iou_local": iou_local,
                "iou_allbox": iou_allbox,
                "iou_allhull": iou_allhull,
                "box_total_bits": len(objs_data) * BOX_BITS,
                "hull_total_bits": sum(o["hull_bits"] for o in objs_data),
            })
            frame_groups[(sc, fr)].append(s_idx)

    z_bev.close()
    print(f"Extracted {len(samples)} car-frame samples across {len(EVAL_SCENES)} scenes ({len(pair_audit)} car-object pairs).")
    print(f"Unbudgeted mean IoU | Local={100*np.mean([s['iou_local'] for s in samples]):.2f}% | "
          f"All-Box={100*np.mean([s['iou_allbox'] for s in samples]):.2f}% ({np.mean([s['box_total_bits'] for s in samples]):.0f} bit) | "
          f"All-Hull={100*np.mean([s['iou_allhull'] for s in samples]):.2f}% ({np.mean([s['hull_total_bits'] for s in samples]):.0f} bit)")

    # 3. Negative-gain root-cause audit by RSU point count
    print("\n=== Negative-gain audit by RSU point count ===")
    arr_a = np.array(pair_audit)
    for lo, hi, lbl in [(1, 4, "1-4 pts"), (5, 14, "5-14 pts"), (15, 49, "15-49 pts"), (50, 99999, "50+ pts")]:
        sub = arr_a[(arr_a[:, 0] >= lo) & (arr_a[:, 0] <= hi)]
        if len(sub) == 0:
            continue
        d01, d12 = sub[:, 2], sub[:, 3]
        print(f"  RSU {lbl:<9} (n={len(sub):4d}): 0->box mean={d01.mean()*100:+.3f}pp (neg={100*(d01<-1e-6).mean():4.1f}%, pos={100*(d01>1e-6).mean():4.1f}%) | "
              f"box->hull mean={d12.mean()*100:+.3f}pp (neg={100*(d12<-1e-6).mean():4.1f}%, pos={100*(d12>1e-6).mean():4.1f}%)")

    # 4. Fixed-budget evaluation (LOSO cross-validation for ExtraTrees)
    def render_sample(s, choices):
        canvas = np.zeros((SIDE, SIDE), dtype=bool)
        for od, ch in zip(s["objs"], choices):
            m = od["m0"] if ch == 0 else (od["m1"] if ch == 1 else od["m2"])
            if m is not None:
                r0, r1, c0, c1, ins = m
                canvas[r0:r1, c0:c1] |= ins
        return eval_iou_mask(canvas, s["gt"], roi_mask)[0]

    def mckp_greedy(objs, g01_list, g12_list, budget):
        """Multiple-choice knapsack greedy maximizing marginal dIoU / dbits."""
        choices = [0] * len(objs)
        used = 0
        # Iteratively take highest positive efficiency upgrade (0->1, 0->2, or 1->2)
        while True:
            best_eff, best_act = 0.0, None
            for i, od in enumerate(objs):
                hb = od["hull_bits"]
                if choices[i] == 0:
                    if used + BOX_BITS <= budget and g01_list[i] > 0:
                        eff = g01_list[i] / BOX_BITS
                        if eff > best_eff:
                            best_eff, best_act = eff, (i, 1, BOX_BITS)
                    if used + hb <= budget and (g01_list[i] + g12_list[i]) > 0:
                        eff = (g01_list[i] + g12_list[i]) / hb
                        if eff > best_eff:
                            best_eff, best_act = eff, (i, 2, hb)
                elif choices[i] == 1:
                    diff = hb - BOX_BITS
                    if diff > 0 and used + diff <= budget and g12_list[i] > 0:
                        eff = g12_list[i] / diff
                        if eff > best_eff:
                            best_eff, best_act = eff, (i, 2, diff)
            if best_act is None:
                break
            idx, new_c, cost = best_act
            choices[idx] = new_c
            used += cost
        return choices, used

    def feats_of(od):
        return [od["n_car"], od["n_rsu"], od["box_w"], od["box_h"], od["n_hull"], od["d_car"], od["d_rsu"]]

    # Pre-train LOSO ExtraTrees models (one per held-out scene)
    pred_map = {}  # s_idx -> (g01_pred, g12_pred)
    for val_sc in EVAL_SCENES:
        Xtr, y01, y12 = [], [], []
        for s in samples:
            if s["scene"] == val_sc:
                continue
            for od in s["objs"]:
                Xtr.append(feats_of(od))
                y01.append(od["d01"])
                y12.append(od["d12"])
        m01 = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=1).fit(Xtr, y01)
        m12 = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=1).fit(Xtr, y12)
        for s_idx, s in enumerate(samples):
            if s["scene"] != val_sc:
                continue
            Xva = [feats_of(od) for od in s["objs"]]
            pred_map[s_idx] = (m01.predict(Xva), m12.predict(Xva))

    print("\n=== Fixed per-car bit-budget comparison (LOSO across 7 scenes, IoU%) ===")
    print(f"{'Budget':>6} | {'Box-dist':>9} | {'Hull-dist':>9} | {'ET(dIoU/b)':>10} | {'Oracle(dIoU/b)':>14} | {'ET-Box':>7} | {'Ora-Box':>8} | {'Ora-ET':>7}")
    print("-" * 88)
    for B in BUDGETS:
        r_bd, r_hd, r_et, r_or = [], [], [], []
        for s_idx, s in enumerate(samples):
            objs = s["objs"]
            order = sorted(range(len(objs)), key=lambda i: objs[i]["d_car"])
            # Box-by-distance
            ch_b = [0] * len(objs); used = 0
            for i in order:
                if used + BOX_BITS <= B:
                    ch_b[i] = 1; used += BOX_BITS
            r_bd.append(render_sample(s, ch_b))
            # Hull-by-distance
            ch_h = [0] * len(objs); used = 0
            for i in order:
                hb = objs[i]["hull_bits"]
                if used + hb <= B:
                    ch_h[i] = 2; used += hb
            r_hd.append(render_sample(s, ch_h))
            # ExtraTrees (dIoU / dbits)
            p01, p12 = pred_map[s_idx]
            ch_et, _ = mckp_greedy(objs, p01, p12, B)
            r_et.append(render_sample(s, ch_et))
            # Oracle (dIoU / dbits)
            t01 = [od["d01"] for od in objs]
            t12 = [od["d12"] for od in objs]
            ch_or, _ = mckp_greedy(objs, t01, t12, B)
            r_or.append(render_sample(s, ch_or))
        mb, mh, me, mo = [100 * float(np.mean(x)) for x in (r_bd, r_hd, r_et, r_or)]
        print(f"{B:6d} | {mb:8.2f}% | {mh:8.2f}% | {me:9.2f}% | {mo:13.2f}% | {me-mb:+6.2f} | {mo-mb:+7.2f} | {mo-me:+6.2f}")

    # 5. Multi-car deduplicated true downlink payload per frame
    sum_box, ded_box, sum_hull, ded_hull, sum_ora, ded_ora = [], [], [], [], [], []
    jacc_all, jacc_hull = [], []
    for (sc, fr), idxs in frame_groups.items():
        if len(idxs) < 2:
            continue
        sb = sum(samples[i]["box_total_bits"] for i in idxs)
        sh = sum(samples[i]["hull_total_bits"] for i in idxs)
        u_box = {}
        u_hull = {}
        sets_all, sets_hull = [], []
        so = 0
        u_ora = {}
        for i in idxs:
            s = samples[i]
            sa, sh_set = set(), set()
            objs = s["objs"]
            ch_or, used_o = mckp_greedy(objs, [o["d01"] for o in objs], [o["d12"] for o in objs], 2000)
            so += used_o
            for od, c in zip(objs, ch_or):
                oid = od["id"]
                u_box[oid] = BOX_BITS
                u_hull[oid] = od["hull_bits"]
                sa.add(oid)
                if c > 0:
                    cost = BOX_BITS if c == 1 else od["hull_bits"]
                    u_ora[oid] = max(u_ora.get(oid, 0), cost)
                if c == 2:
                    sh_set.add(oid)
            sets_all.append(sa)
            sets_hull.append(sh_set)
        sum_box.append(sb); ded_box.append(sum(u_box.values()))
        sum_hull.append(sh); ded_hull.append(sum(u_hull.values()))
        sum_ora.append(so); ded_ora.append(sum(u_ora.values()))
        for a, b in itertools.combinations(sets_all, 2):
            if a | b:
                jacc_all.append(len(a & b) / len(a | b))
        for a, b in itertools.combinations(sets_hull, 2):
            if a | b:
                jacc_hull.append(len(a & b) / len(a | b))

    print(f"\n=== Multi-car deduplicated downlink payload ({len(sum_box)} multi-car frames) ===")
    print(f"  All-Box  : sum={np.mean(sum_box):7.0f} bit | dedup={np.mean(ded_box):7.0f} bit ({100*(1-np.mean(ded_box)/np.mean(sum_box)):4.1f}% shared savings)")
    print(f"  All-Hull : sum={np.mean(sum_hull):7.0f} bit | dedup={np.mean(ded_hull):7.0f} bit ({100*(1-np.mean(ded_hull)/np.mean(sum_hull)):4.1f}% shared savings)")
    print(f"  Ora@2000 : sum={np.mean(sum_ora):7.0f} bit | dedup={np.mean(ded_ora):7.0f} bit ({100*(1-np.mean(ded_ora)/np.mean(sum_ora)):4.1f}% shared savings)")
    print(f"  All-obj pairwise Jaccard : med={np.median(jacc_all):.3f}, mean={np.mean(jacc_all):.3f}")
    if jacc_hull:
        print(f"  Hull-req pairwise Jaccard: med={np.median(jacc_hull):.3f}, mean={np.mean(jacc_hull):.3f}")


if __name__ == "__main__":
    main()
