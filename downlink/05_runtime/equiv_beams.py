"""Dev-only replay. No changes to frozen modules on disk."""
import json
from unittest.mock import patch
from copy import deepcopy
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from . import qos_lexico_dev as q
from .dev6 import dev, paths, network, single, a, read, D, digest
from .hppo_gae import U, UT
from .math_and_latency_audit_dev import refine_lexico
from .qos_requests import requests

OUT = a.OUT / 'equiv_beams'
from .qos_lexico_dev import (make_override_builder, make_lexico_selector, clock, eval_common_cand,
    obs_fn, power, heuristic_topk, utility, reference)

def episode_lexico(g, slots, model, kind, net, seed, K, arm, crit_set, arm_name):
    st = a.empty(g)
    led = {}
    tab = None
    rows = []
    fix_gate = arm_name in ('slack1_override_fixed', 'lexico_s5')
    use_lex = (arm_name == 'lexico_s5')
    orig_select_rsma = a.ref.select_rsma_action
    orig_builder = a.ref.build_orders_v2
    ov_builder = make_override_builder(orig_builder, crit_set)
    lex_select = make_lexico_selector(orig_select_rsma, crit_set, ov_builder)

    def count_crit_done(act, done):
        if not act:
            return 0
        s = set()
        for _, items, _ in act[1]:
            for u, k, j, take, left in items:
                if j == 1 and (u, k) in crit_set and done[u].get(k, 0) == 0 and take == left:
                    s.add((u, k))
        return len(s)

    for t, (H, G, post) in enumerate(slots):
        start = clock()
        if not t:
            a.encode(model, g)
        base_active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        crit_undeliv = (
            t == 4
            and any(
                d.get(k, 0) == 0
                for u, (s, d) in enumerate(zip(g, st[0]))
                for k in s['o']
                if (u, k) in crit_set
            )
        )
        active = base_active or (fix_gate and crit_undeliv)
        act = w = None
        change = 0

        def step_select(grp, state, pol, cs):
            if use_lex and t == 4:
                return lex_select(grp, state, cs, pol, (1, 2), 'nofb_rel')
            return a.select(grp, state, pol, cs)

        if active and kind == 'RSMA':
            cs, ws = a.fast(g, H, post, t, 'CPM', legacy8=False)
            act = step_select(g, st, 'CPM', cs)
            if act:
                w = ws[act[2]].copy()
        elif active:
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            c, w = eval_common_cand(h, var, S)
            cs = [c]
            ws = [w]
            ps = [None]
            if net is not None:
                x = obs_fn(g, st, H, t)
                props = (
                    [
                        (*power(j, z, len(g)), 'M' if j > 31 else 'P')
                        for j, z in q.learned_topk(net, x[None], K)
                    ]
                    if x is not None
                    else []
                )
            else:
                props = heuristic_topk(g, st, H, K) if kind == 'heur95' else []
            if props:
                beams = a.ar.beams(h, var, np.stack([r[0] for r in props]), True)
                caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
                for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
                    cs.append((m, ids, cap, len(ws)))
                    ws.append(wi)
                    ps.append(p)
            act = step_select(g, st, 'CPM', cs)
            if act:
                ix = act[2]
                w = ws[ix]
                if arm and act[3][-1] == 'M':
                    if use_lex and t == 4:
                        # Refine power ratio under the same lexicographic objective
                        c0 = count_crit_done(act, st[0])
                        act_r, w_r, ch_r = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
                        if count_crit_done(act_r, st[0]) >= c0:
                            act, w, change = act_r, w_r, ch_r
                    else:
                        act, w, change = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
        a.wire(g, act)
        ms = (clock() - start) / 1e6
        st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
        if tab is None:
            tab = reference(g)
        scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
        rows.append([
            g[0]['sc'], g[0]['fr'], seed, arm, t,
            100 * utility(tab, st[0]),
            100 * np.mean([u for u, v in scores]),
            100 * np.mean([v for u, v in scores if v is not None]),
            ms if active else 0,
            change,
            *[r.get(k, 0) for k in ['sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p']],
            len(g),
        ])
    return rows


def canonical(x):
    if isinstance(x,dict):
        return {k:canonical(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return tuple(map(canonical,x))
    if isinstance(x,(np.ndarray,np.generic)):
        return (x.dtype.str,x.shape,x.tobytes())
    return x

def replay(args, fast=False, strict=False):
    g,slots,model,job,req,arm=args
    keys={(r['car'],r['obj']) for r in req}
    def count(act,done):
        return len({(u,k) for _,items,_ in act[1] for u,k,j,take,left in items
                    if j==1 and (u,k) in keys and not done[u].get(k,0) and take==left})
    original=a.apply
    refine=q.refine
    lookup=q.learned_topk
    hist=[]
    props=[]
    last=[]
    def top(*args):
        x=lookup(*args)
        props.append(canonical(x))
        return x
    def refine_once(*args):
        if len(hist)==4:
            last.append(1)
            if strict:
                sel=q.make_lexico_selector(a.ref.select_rsma_action,keys,a.ref.build_orders_v2)
                return refine_lexico(*args,sel,count)
        return refine(*args)
    def apply(st,led,act,pol,w,G,t):
        before=deepcopy(st[0])
        snap=canonical([act,w,a.wire(g,act)])
        result=original(st,led,act,pol,w,G,t)
        hull=sum(not before[u].get(k,0) and result[0][0][u].get(k,0)==2 for u,k in keys)
        hist.append((snap,canonical(result),hull,tuple(props)))
        props.clear()
        return result
    with patch.object(q,'episode_lexico',episode_lexico if fast else q.episode_lexico),patch.object(a,'apply',apply),patch.object(q,'refine',refine_once),patch.object(q,'learned_topk',top):
        result=q.trace_arm_lex(*args)
    result.pop('act_ms')
    assert len(hist)==5
    return hist,result,len(last)

def pct(x):
    return np.percentile(x,[50,95]).tolist()

@torch.inference_mode()
def main():
    assert not (OUT/'rows.json').exists()
    model,groups=dev()
    jobs=[]
    for kind,i,path in paths():
        if kind=='pair_v2':
            assert digest(path)==read(D/'manifest.json')['weights'][path.relative_to(a.OUT).as_posix()]
            jobs.append(('pair_v2_K5r',kind,network(path),i,5,1))
    cases=[]
    for g in groups:
        if g[0]['fr']!=50: continue
        a.encode(model,g)
        slots=a.slots(g)
        req=requests(g)[0]
        cases.extend((g,slots,model,j,req,'lexico_s5') for j in jobs)
    assert len(cases)==126
    rows=[]
    for args in cases:
        ref=replay(args)
        alt=replay(args,strict=True)
        opt=replay(args,fast=True)
        assert ref==opt, (ref[1]['scene'],ref[1]['seed'])
        rows.append(dict(ref[1],checked=ref[2],strict_diff=ref!=alt,
                         strict_action=ref[0][-1][0]!=alt[0][-1][0],
                         hull5=ref[0][-1][2],strict_hull5=alt[0][-1][2],times=[]))
    print('checks', {k:sum(r[k] for r in rows) for k in ['checked','strict_diff','strict_action','hull5','strict_hull5','dual_tx','dual_rx']})
    orig=q.episode_lexico
    for fn in [orig,episode_lexico]:
        with patch.object(q,'episode_lexico',fn):
            q.trace_arm_lex(*cases[0])
    for rep in range(2):
        for i,args in enumerate(cases):
            ms={}
            for k in ([0,1] if (i+rep)%2 else [1,0]):
                with patch.object(q,'episode_lexico',[orig,episode_lexico][k]):
                    record=q.trace_arm_lex(*args)
                ms[['old','new'][k]]=record.pop('act_ms')
                assert all(v==rows[i][key] for key,v in record.items())
            rows[i]['times'].append(ms)
    stats={}
    for k in ['old','new']:
        runs=[[v for r in rows for v in r['times'][i][k]] for i in range(2)]
        stats[k]=dict(runs=list(map(pct,runs)),all=pct(sum(runs,[])),n=len(runs[0]),
                      first=pct([m[k][0] for r in rows for m in r['times'] if m[k]]))
    print(stats)
    with (OUT/'rows.json').open('x') as f:
        json.dump(dict(stats=stats,rows=rows),f)

if __name__=='__main__':
    lim,noise,pt_patch=single()
    with lim,noise,pt_patch:
        main()
