"""Build cached 350-snapshot training pool from the exact 7 TRAIN scenes ONLY.

Uses the exact same LiDAR/BEV/annotation/codec/motion/ExtraTrees encoding pipeline
as downlink/step2b_data.py, generalized to 50 frames per scene (range(2, 100, 2) + [99]).
Strictly contains:
  - 35-snapshot subset:  frames [10, 30, 50, 70, 90] (verified against tmp_2b_groups)
  - 140-snapshot subset: frames [2, 5, 10, 15, ..., 95] -> wait, to be a strict subset of
    350, we use 20 frames from the 50 frames:
      FRAMES_35  = [10, 30, 50, 70, 90]
      FRAMES_140 = sorted(set(FRAMES_35) | set(range(4, 100, 6)))  # check len == 20 below
      FRAMES_350 = sorted(list(range(2, 100, 2)) + [99])           # len == 50

NEVER touches dev scenes or holdout37.

Run: python -B -m downlink.ppo_scale2_data
"""
import collections
import io
import json
import pickle
import struct
import time
import zipfile
import cv2
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from unittest.mock import patch

from . import step2a as a
from .audit_motion import motion
from .evaluate import codec
from .probe_graded_budget import ROOT, load_annotations_for_tokens, read_lidar, rot, sensor_pose

TRAIN = (15, 26, 39, 49, 59, 72, 86)
FRAMES_35 = [10, 30, 50, 70, 90]
FRAMES_350 = sorted(list(range(2, 100, 2)) + [99])  # 50 frames/scene -> 350 snapshots
# Pick 20 evenly spaced frames strictly inside FRAMES_350 that include all of FRAMES_35
_extra_15 = [f for f in FRAMES_350 if f not in FRAMES_35]
FRAMES_140 = sorted(FRAMES_35 + [_extra_15[int(round(i * (len(_extra_15) - 1) / 14))] for i in range(15)])
assert len(FRAMES_35) == 5
assert len(FRAMES_140) == 20 and set(FRAMES_35).issubset(FRAMES_140)
assert len(FRAMES_350) == 50 and set(FRAMES_140).issubset(FRAMES_350)

OUT_CACHE = ROOT / 'tmp_scale2_350'


def load_frames(extra, frame_list, codec_fn):
    frame_set = set(frame_list)
    extra_set = set(extra)
    bev = zipfile.ZipFile(ROOT / 'bev.zip')
    data = []
    frames = [
        r for r in map(json.loads, (ROOT / 'frames.jsonl').open())
        if (r['split'], r['scene_index']) in extra_set and r['frame'] in frame_set
    ]
    by, bad = load_annotations_for_tokens([r['sample_token'] for r in frames])
    index = json.loads((ROOT / 'lidar-index.json').read_text())
    t0 = time.time()
    for idx_r, r in enumerate(frames):
        def cloud(s):
            T = sensor_pose(s)
            p = np.frombuffer(read_lidar(index, s['file']), '<f4').reshape(-1, 5)[:, :3]
            w = p @ T[:3, :3].T + T[:3, 3]
            return T, w, cKDTree(w)

        rs = cloud(r['sensors']['0'])
        ann = []
        for an in by[r['sample_token'].encode()]:
            if an['instance_token'] in bad:
                continue
            p = np.array(an['translation'])
            d = np.array(an['size'])[[1, 0, 2]] / 2
            R = rot(an['rotation'])
            if np.linalg.norm(p[:2] - rs[0][:2, 3]) > 120:
                continue

            def hits(c, p=p, d=d, R=R):
                q = c[1][c[2].query_ball_point(p, np.linalg.norm(d))]
                return q[(abs((q - p) @ R) <= d).all(1), :2]

            h = hits(rs) if np.linalg.norm(p[:2] - rs[0][:2, 3]) <= 70 else np.empty((0, 2))
            ann.append((p, d, R, h, hits))

        for i, s in r['sensors'].items():
            if i == '0':
                continue
            car = cloud(s)
            T = car[0]
            off = T[:2, 3]
            gt = np.rot90(np.load(io.BytesIO(bev.read(r['offline_labels'][i])))['arr_0'] == 10, 2)
            x, y = np.meshgrid((np.arange(256) + .5) * .25 - 32, (np.arange(256) + .5) * .25 - 32, indexing='ij')
            valid = (x * x + y * y >= 9) & (x * x + y * y <= 30 ** 2)
            objs = {}
            base = np.zeros_like(valid)
            for oid, (p, d, R, h, hits) in enumerate(ann):
                pred = np.zeros((5, 256, 256), bool)
                if not 2.5 < np.linalg.norm(p[:2] - T[:2, 3]) < 36:
                    continue
                l = hits(car) - off

                def rect(q):
                    return cv2.minAreaRect(q.astype('f'))

                def draw(j, q):
                    if len(q) < 3:
                        return
                    (ca, cb), (w, v), t = rect(q @ T[:2, :2])
                    c = np.cos(np.deg2rad(t))
                    u = np.sin(np.deg2rad(t))
                    X = x - ca
                    Y = y - cb
                    pred[j] |= (abs(c * X + u * Y) <= w / 2 + .125) & (abs(-u * X + c * Y) <= v / 2 + .125)

                draw(0, l)
                if len(h) < 3:
                    base |= pred[0]
                    continue
                rsu = rs[0][:2, 3]
                raw = h - rsu
                (ca, cb), (w, v), t = rect(raw)
                packet = struct.pack('>HhhHHh', oid, *np.rint(np.array([ca, cb, w, v, t]) * 100).astype(int))
                ca, cb, w, v, t = np.array(struct.unpack('>HhhHHh', packet)[1:]) / 100
                box = cv2.boxPoints(((ca, cb), (w, v), t)) + rsu - off
                hp = cv2.convexHull(raw.astype('f')).reshape(-1, 2)
                hp = np.unique(np.rint(hp * 20).astype('>i2'), axis=0)
                wire = struct.pack('>HB', oid, len(hp)) + hp.tobytes()
                hull = np.frombuffer(wire[3:], '>i2').reshape(-1, 2) / 20 + rsu - off
                for j, q in enumerate([box, hull, cv2.boxPoints(rect(hull))], 1):
                    draw(j, np.vstack([l, q]))
                f = [len(h), w, v, len(hp), np.linalg.norm(raw.mean(0) + rsu - off), np.linalg.norm(raw.mean(0)), len(l)]
                objs[oid] = dict(m=[np.flatnonzero(m & valid) for m in pred], f=f, c=[0, 96, len(wire) * 8])
                if codec_fn:
                    payload, decoded = codec_fn(oid, raw)
                    draw(4, np.vstack([l, decoded + rsu - off]))
                    objs[oid]['m'][4] = np.flatnonzero(pred[4] & valid)
                    objs[oid]['c'] += [0, len(payload) * 8]
                    objs[oid]['raw'] = raw
                    objs[oid]['bytes'] = {1: packet, 2: wire, 4: payload}
            data.append(dict(sc=r['scene_index'], fr=r['frame'], xy=off - rs[0][:2, 3], g=(gt & valid).ravel(), b=(base & valid).ravel(), o=objs))
        if (idx_r + 1) % 50 == 0 or idx_r + 1 == len(frames):
            print(f'loaded {idx_r+1}/{len(frames)} frames ({time.time()-t0:.1f}s)', flush=True)
    return data


def prepare():
    if OUT_CACHE.exists():
        print(f'Cache already exists: {OUT_CACHE}', flush=True)
        return
    model, ev = a.data()
    assert set(TRAIN).isdisjoint(g[0]['sc'] for g in ev)
    print(f'FRAMES_35 ({len(FRAMES_35)}): {FRAMES_35}', flush=True)
    print(f'FRAMES_140 ({len(FRAMES_140)}): {FRAMES_140}', flush=True)
    print(f'FRAMES_350 ({len(FRAMES_350)}): first5={FRAMES_350[:5]} last5={FRAMES_350[-5:]}', flush=True)
    groups = collections.defaultdict(list)
    for s in load_frames([('train', i) for i in TRAIN], FRAMES_350, codec):
        groups[s['sc'], s['fr']].append(s)
    gs = list(groups.values())
    assert len(gs) == 350, f'Expected 350, got {len(gs)}'
    meta = motion(gs)
    for g in gs:
        for s in g:
            for k, o in s['o'].items():
                o['motion'] = meta[f"{s['sc']}/{s['fr']}/{s['car']}/{k}"]
                if o['motion'][1] is None:
                    o['motion'][1] = [0., 0.]
        a.encode(model, g)

    # Verify the 35-snapshot subset matches tmp_2b_groups scene/frame/object counts
    old_gs = pickle.loads((ROOT / 'tmp_2b_groups').read_bytes())
    old_map = {(g[0]['sc'], g[0]['fr']): g for g in old_gs}
    new_35 = {(g[0]['sc'], g[0]['fr']): g for g in gs if g[0]['fr'] in FRAMES_35}
    assert set(old_map.keys()) == set(new_35.keys())
    for key in old_map:
        assert len(old_map[key]) == len(new_35[key])
        for so, sn in zip(old_map[key], new_35[key]):
            assert set(so['o'].keys()) == set(sn['o'].keys())
    print('Verified 35-snapshot subset matches tmp_2b_groups!', flush=True)

    with OUT_CACHE.open('wb') as f:
        pickle.dump(gs, f)
    print(f'Saved {OUT_CACHE} ({OUT_CACHE.stat().st_size / 1e6:.1f} MB)', flush=True)


if __name__ == '__main__':
    with threadpool_limits(1), patch.object(a.ar, 'N', a.NOISE), patch.object(a.ar.phy, 'PT', a.PT):
        prepare()
