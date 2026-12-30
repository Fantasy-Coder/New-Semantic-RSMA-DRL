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
from .qos_screen import requests

OUT = a.OUT / 'equiv_topk'
# Frozen droo_fair_audit.learned_topk with only score extraction vectorized.
@torch.no_grad()
def fast_topk(net, x, K):
    """Return top-(K-1) non-Common (j, z) by exact 3-level log-probability."""
    f = net.enc(x[:, :, :12]) * x[:, :, :1]
    n = x[:, :, 0].sum(1, keepdim=True)
    pooled = f.sum(1) / n
    active = x[:, :, 1] > 0
    valid = active[:, :, None] & active[:, None, :] & ~torch.eye(5, dtype=torch.bool)[None]
    compat = (1 - x[:, :, 12:]) * valid
    ctx = torch.cat([
        n / 5,
        active.float().mean(1, keepdim=True),
        compat.amax((1, 2))[:, None],
        (compat.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1))[:, None],
    ], 1)
    lm = net.mode(torch.cat([pooled, ctx], 1))
    lmp = lm.log_softmax(1)[0]
    count = U.sum(1)
    groups = (U @ f) / count[:, None]
    corr = x[:, :, 12:]
    pair = ((U @ corr) * U).sum(2) / (count * (count - 1)).clamp_min(1)
    extra = torch.stack([count.expand_as(pair) / 5, pair], 2)
    bad = (x[:, :, 1] <= 0).float() @ U.T > 0

    cands = []
    for m_idx in (1, 2):
        mode_oh = F.one_hot(torch.tensor([m_idx]), 3).float()
        lg = net.group(torch.cat([groups, mode_oh[:, None].expand(-1, 31, -1), extra], 2)).squeeze(2)
        lg = lg.masked_fill(bad, -1e9)
        lgp = lg.log_softmax(1)[0]
        valid_q = torch.nonzero(~bad[0], as_tuple=False).flatten().tolist()
        scores = (lmp[m_idx] + lgp).tolist()
        for q in valid_q:
            score = scores[q]
            j = 1 + q + (31 if m_idx == 2 else 0)
            cands.append((score, j, m_idx, q))
    cands.sort(key=lambda z: -z[0])
    out = []
    for _, j, m_idx, q in cands[:max(K - 1, 0)]:
        mode_oh = F.one_hot(torch.tensor([m_idx]), 3).float()
        cc = torch.cat([groups[0:1, q], mode_oh], 1)
        alpha = net.alpha(torch.cat([pooled, cc, extra[0:1, q]], 1))
        link = (corr @ UT[j, :, None]) / count[q, None, None]
        v = net.private(torch.cat([f, cc[:, None].expand(-1, 5, -1), link], 2)).squeeze(2)
        mu = torch.cat([alpha, v], 1)[0].numpy()
        out.append((j, mu))
    return out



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
    lookup=fast_topk if fast else q.learned_topk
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
    with patch.object(a,'apply',apply),patch.object(q,'refine',refine_once),patch.object(q,'learned_topk',top):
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
    orig=q.learned_topk
    for fn in [orig,fast_topk]:
        with patch.object(q,'learned_topk',fn):
            q.trace_arm_lex(*cases[0])
    for rep in range(2):
        for i,args in enumerate(cases):
            ms={}
            for k in ([0,1] if (i+rep)%2 else [1,0]):
                with patch.object(q,'learned_topk',[orig,fast_topk][k]):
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
    lim,noise,power=single()
    with lim,noise,power:
        main()
