"""Observe the frozen replay. No policy consumes the flags computed here."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from .dev6 import D as frozen, a, episode, network, paths, single, digest, dev, read, save
from .droo_fair_audit import eval_common_cand

OUT=a.OUT/'qos_screen'

def requests(g):
    req=[];unique={}
    for u,s in enumerate(g):
        for k,o in s['o'].items():
            d,v=np.asarray(o['motion'],dtype=float)
            assert np.isfinite([d,v]).all()
            distance=np.linalg.norm(d)
            tcpa=np.clip(-d.dot(v)/max(v.dot(v),1e-9),0,2)
            gap=np.linalg.norm(d+tcpa*v)
            if not (3<=distance<=30 and gap<=15):continue
            assert np.isclose(o['rel'],1-gap/30)
            raw=o['bytes'][1]
            assert len(raw)*8==96 and raw==unique.setdefault(k,raw)
            req.append(dict(car=u,obj=k,distance=distance,cpa=gap,t_cpa=tcpa,
                            local_points=int(o['f'][6]),eligible=bool(max(o['base'][1:3])>o['base'][0])))
    return req,len(unique)

def check_common(g,slot,req,n):
    H,G,post=slot
    h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,0)))
    c,w=eval_common_cand(h,var,S)
    cap=int(c[2][:,0].min())//8*8
    rates=a.ar.rates(G[None],w[None],a.RES)[0,0,:,0]
    assert a.ref.HEADER==48
    bits=n*(96+a.ref.HEADER)
    decoded=min((rates[r['car']] for r in req),default=0.)
    return dict(union_bits=bits,scheduled_cap=cap,min_target_actual=decoded,
                fits=bool(bits<=cap and bits<=decoded) if req else None)

def trace(g,slots,model,job,req,prior):
    label,kind,net,seed,K,arm=job
    seen=[dict(attempt=[],rx=[],first=None,level=None) for r in req]
    idx={(r['car'],r['obj']):i for i,r in enumerate(req)}
    assert len(idx)==len(req)
    orig=a.apply
    def observe(st,ledger,act,pol,w,G,t):
        after=orig(st,ledger,act,pol,w,G,t)
        if not act:return after
        packets=act[1]
        actual=a.ar.rates(G[None],w[None],a.RES)[0,0]
        for size,items,common in packets:
            for u,k,j,take,left in items:
                if (u,k) not in idx:continue
                rec=seen[idx[u,k]]
                if rec['first'] is not None:continue
                event=[t+1,j,int(common),take]
                rec['attempt'].append(event)
                if packets[0][0]<=actual[u,0] and (common or size<=actual[u,1]):
                    rec['rx'].append(event)
        for (u,k),i in idx.items():
            if k in after[0][0][u] and seen[i]['first'] is None:
                level=after[0][0][u][k]
                assert sum(ev[3] for ev in seen[i]['rx'] if ev[1]==level)==g[u]['o'][k]['c'][level]
                seen[i].update(first=t+1,level=level)
        return after
    with patch.object(a,'apply',observe):
        rows=episode(g,slots,model,kind,net,seed,K,arm)
    elapsed=0.;serial=[]
    for r in rows:
        origrow=prior[label][tuple(r[:5])]
        assert max(abs(v-w) for j,(v,w) in enumerate(zip(r,origrow,strict=True)) if j!=8)<1e-10
        assert (r[8]>0)==(origrow[8]>0)
        elapsed+=origrow[8]+1
        serial.append(elapsed)
    for rec,r in zip(seen,req,strict=True):
        if rec['first'] is not None:
            rec.update(status='complete',serial_ms=serial[rec['first']-1])
        else:
            reason=('partial' if rec['rx'] else 'lost' if rec['attempt'] else
                    'unscheduled' if r['eligible'] else 'excluded')
            rec.update(status=reason,serial_ms=None)
    return dict(method=label,seed=seed,events=seen)

def main():
    assert not (OUT/'events.json').exists()
    info=read(frozen/'manifest.json')
    for name,sha in info['inputs'].items():assert digest(a.ar.ROOT/name)==sha
    jobs=[('Common','Common',None,-1,1,0),('RSMA','RSMA',None,-1,1,0),
          ('heur95_K5r','heur95',None,-1,5,1)]
    for kind,i,path in paths():
        assert digest(path)==info['weights'][path.relative_to(a.OUT).as_posix()]
        net=network(path)
        for K in ([2,5] if kind=='pair_v2' else [5]):jobs.append((f'{kind}_K{K}r',kind,net,i,K,1))
    prior={k:{tuple(r[:5]):r for r in v} for k,v in read(frozen/'rows.json').items()}
    model,gs=dev();frames=[]
    for g in gs:
        if g[0]['fr']!=50:continue
        a.encode(model,g)
        slots=a.slots(g)
        req,n=requests(g)
        frames.append(dict(scene=g[0]['sc'],frame=50,vehicles=len(g),requests=req,
                           common=check_common(g,slots[0],req,n),
                           replay=[trace(g,slots,model,job,req,prior) for job in jobs]))
    assert len(frames)==21 and len(jobs)==21
    save(OUT/'events.json',frames)
    print('Matched',len(frames)*len(jobs)*5,'frozen rows')
if __name__=='__main__':
    lim,noise,power=single()
    with lim,noise,power:main()
