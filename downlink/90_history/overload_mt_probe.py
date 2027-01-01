"""Standalone overload probe on the 7 existing 5-car confirm scenes.

Sweeps RSU transmit antennas Mt in {4, 3, 2} (overload ratio M/Mt in {1.25, 1.67, 2.50})
using math search (legacy8=False) without touching frozen weights, physical layer
constants, or frozen result directories.

Run: python -B -m downlink.overload_mt_probe
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import dev6 as dv
from . import joint_ablation_p1_fix as fixed
from . import joint_screen as js
from . import qos_requests as qs
from .unified_final37 import load_unified_holdout37

a = fixed.a
j = fixed.j
f2 = fixed.f2

OUT = a.OUT / 'overload_micro_dev37'
OUT.mkdir(parents=True, exist_ok=True)


import inspect, hashlib, pickle
from . import step2a_kernels as sk

def slots_mt(g,mt):
    # Nested array: keep the same physical antenna samples, including posterior noise.
    result=[]
    for H,G,post in a.slots(g):
        def subset(group,h,e,rng,H=H,post=post):
            full=H.copy()
            full[:,:mt]=h
            mean,var,S=post(group,full,e,rng)
            return mean[:,:mt].copy(),var,S[:,:,:mt].copy()
        result.append((H[:,:mt].copy(),G[:,:mt].copy(),subset))
    return result

def make_search_mt(mt):
    src=inspect.getsource(sk.search)
    assert src.count(',4,n+1)')==3
    env=vars(sk).copy()
    exec(src.replace(',4,n+1)',f',{mt},n+1)'),env)
    return env['search']

def eval_episode(g, model, pol: str, slot_data):
    st, led = a.empty(g), {}
    f2.encode(model, g)
    tab = j.reference(g)
    scores = []
    trace=[]
    dual_tx = 0
    dual_rx = 0
    for t, (H, G, post) in enumerate(slot_data):
        active = any(
            o['base'][l] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for l in (1, 2)
            if l > d.get(k, 0)
        )
        act = w = None
        if active:
            cs, W = a.fast(g, H, post, t, pol, legacy8=False)
            act = a.select(g, st, pol, cs)
            if act is not None:
                if pol == 'N':
                    w = cs[act[2]]
                else:
                    w = W[act[2]]
        st, led, rec = a.apply(st, led, act, pol, w, G, t)
        if rec.get('sent_c', 0) and rec.get('sent_p', 0):
            dual_tx += 1
            if rec.get('rx_c', 0) and rec.get('rx_p', 0):
                dual_rx += 1
        trace.append(hashlib.sha256(pickle.dumps((act,w,st,led,rec),5)).hexdigest())
        vals = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
        near = [z for _, z in vals if z is not None]
        scores.append([
            j.utility(tab, st[0]),
            float(np.mean([u for u, _ in vals])),
            float(np.mean(near)) if near else float('nan'),
        ])
    req, _ = qs.requests(g)
    ok = sum(st[0][r['car']].get(r['obj'], 0) >= 1 for r in req)
    arr = 100.0 * np.nanmean(scores, axis=0)
    return dict(
        trace=trace, sc=int(g[0]['sc']),
        fr=int(g[0]['fr']),
        u100=float(arr[0]),
        glob_iou=float(arr[1]),
        near_iou=float(arr[2]),
        req_ok=int(ok),
        req_tot=int(len(req)),
        dual_tx=int(dual_tx),
        dual_rx=int(dual_rx),
    )


def summarize(eps_by_pol):
    out = {}
    for pol, eps in eps_by_pol.items():
        req_ok = sum(e['req_ok'] for e in eps)
        req_tot = sum(e['req_tot'] for e in eps)
        out[pol] = dict(
            n_snaps=len(eps),
            n_scenes=len({e['sc'] for e in eps}),
            u100=float(np.mean([e['u100'] for e in eps])),
            glob_iou=float(np.mean([e['glob_iou'] for e in eps])),
            near_iou=float(np.mean([e['near_iou'] for e in eps])),
            delivery_pct=100.0 * req_ok / req_tot if req_tot else 0.0,
            req_ok=req_ok,
            req_tot=req_tot,
            dual_tx=sum(e['dual_tx'] for e in eps),
            dual_rx=sum(e['dual_rx'] for e in eps),
        )
    return out


def main():
    l, n, p = dv.single()
    with l, n, p:
        assert a.ar.phy.PT == j.EXPECTED_PT
        assert a.ar.N == j.EXPECTED_NOISE
        assert float(getattr(a, 'RES', 1e-4)) == 1e-4

        model, _, groups_all, ids = load_unified_holdout37()
        assert not set(ids) & set(j.h.TRAIN)
        groups5 = [g for g in groups_all if len(g) == 5]
        sc5 = sorted({g[0]['sc'] for g in groups5})
        print(f'Loaded {len(groups5)} 5-car snapshots from {len(sc5)} scenes: {sc5}', flush=True)
        assert len(groups5) == 35 and len(sc5) == 7

        assert not (OUT/'summary.json').exists()
        for g in groups5:
            for t,((h,G,post),(h4,G4,post4)) in enumerate(zip(a.slots(g),slots_mt(g,4),strict=True)):
                assert np.array_equal(h,h4) and np.array_equal(G,G4)
                for x,y in zip(post(g,h,.02,np.random.default_rng(a.seed(g,t))),post4(g,h4,.02,np.random.default_rng(a.seed(g,t))),strict=True):
                    assert np.array_equal(x,y)
        pols = ['OMA', 'N', 'P', 'C', 'CPM']
        label_map = {'OMA': 'OMA-TDMA', 'N': 'NOMA-2U', 'P': 'SDMA', 'C': 'Common', 'CPM': 'RSMA'}
        all_results = {}
        t0 = time.perf_counter()

        for mt in (4, 3, 2):
            tm = time.perf_counter()
            print(f'\n=== Running Mt={mt} (overload ratio M/Mt={5/mt:.2f}) ===', flush=True)
            with patch.object(a,'search',make_search_mt(mt)):
                slot_cache = [slots_mt(g, mt) for g in groups5]
                eps_by_pol = {pol: [] for pol in pols}
                for idx, (g, sdata) in enumerate(zip(groups5, slot_cache)):
                    for pol in pols:
                        eps_by_pol[pol].append(eval_episode(copy.deepcopy(g), model, pol, sdata))
                    if (idx + 1) % 7 == 0 or idx + 1 == len(groups5):
                        print(f'  Mt={mt}: {idx+1}/{len(groups5)} snaps ({time.perf_counter()-tm:.1f}s)', flush=True)

            if mt==4:
                for idx,g in enumerate(groups5):
                    base=a.slots(g)
                    for pol in pols:
                        assert eval_episode(copy.deepcopy(g),model,pol,base)==eps_by_pol[pol][idx],(idx,pol)
                print('Frozen 875 slot check passed',flush=True)
            summ = summarize(eps_by_pol)
            all_results[str(mt)] = dict(
                mt=mt,
                overload_ratio=round(5 / mt, 4),
                summary=summ,
                episodes=eps_by_pol,
            )
            for pol in pols:
                s = summ[pol]
                print(
                    f"  {label_map[pol]:8s}: 100J={s['u100']:.4f}  glob={s['glob_iou']:.3f}%  near={s['near_iou']:.3f}%  "
                    f"del={s['delivery_pct']:.2f}% ({s['req_ok']}/{s['req_tot']})  dual={s['dual_tx']}/{s['dual_rx']}",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        print(f'\nTotal elapsed: {elapsed:.1f}s', flush=True)

        (OUT / 'summary.json').write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding='utf-8')

        lines = [
            '# 5 车确认场景降天线过载探针（`Mt = 4, 3, 2`，数学搜索，`legacy8=False`）',
            '',
            f'- 场景数：`{len(sc5)}` 个 5 车确认场景（`{sc5}`），共 `{len(groups5)}` 个快照（每快照 5 槽，`175` 槽/方案/`Mt`）。',
            '- 物理层：`dv.single()` 冻结 `PT` / `N` / `RES`，冻结 microMix 块衰落，按前 Mt 列截取同一信道及后验样本。四天线 875 槽与原生 a.slots 和 search 逐槽哈希一致。香农、常规装包、数学搜索，非 URLLC 测试。',
            '- 说明：固定 5 车真实 V2X-Sim 几何，通过降低 RSU 发射天线数 `Mt` 制造更重度过载，不动冻结权重、不动主分支。',
            '',
            '| `Mt` | 过载比 `M/Mt` | 方案 | `100J` | 全局 IoU (%) | 近场 IoU (%) | 交付率 (%) | 双发/双收 | `RSMA − base` (`100J`) |',
            '| :---: | :---: | :--- | ---: | ---: | ---: | ---: | :---: | ---: |',
        ]
        for mt in (4, 3, 2):
            summ = all_results[str(mt)]['summary']
            rsma_u = summ['CPM']['u100']
            for pol in pols:
                s = summ[pol]
                diff = '基准' if pol == 'CPM' else f'{rsma_u - s["u100"]:+.4f}'
                lines.append(
                    f"| {mt} | {5/mt:.2f} | `{label_map[pol]}` | {s['u100']:.4f} | {s['glob_iou']:.3f} | "
                    f"{s['near_iou']:.3f} | {s['delivery_pct']:.2f} ({s['req_ok']}/{s['req_tot']}) | "
                    f"{s['dual_tx']}/{s['dual_rx']} | {diff} |"
                )
        (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        print(f'Saved {OUT / "summary.json"} and {OUT / "report.md"}', flush=True)


if __name__ == '__main__':
    main()
