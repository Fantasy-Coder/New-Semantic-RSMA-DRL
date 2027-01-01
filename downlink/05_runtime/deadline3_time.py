from .deadline3 import setup,D,d,eq,np
from . import stage3a_deadline_eval as ev
from unittest.mock import patch
from collections import Counter
import gzip,json

def write(name,data):
    with gzip.open(D/name,'xt',encoding='utf8') as f:json.dump(data,f,default=lambda x:x.item())

def run():
    for arm in ['orig','lexico_s5']:
        r=d.read(D/(arm+'.json'))
        assert r['slots_checked']==11025 and not any(r[k] for k in ('cap_missing','tol_violations','disc_mismatches'))
    m,gs,jobs=setup()
    cases=[]
    for g in gs:
        d.a.encode(m,g)
        req=ev.requests(g)[0]
        cases.append((g,d.a.slots(g),req,{(r['car'],r['obj']) for r in req}))
    def execute(case,job):
        g,sl,req,crit=case
        return eq.episode_lexico_fast(g,sl,m,*job[1:],crit,'lexico_s5')
    for n in sorted({len(g) for g in gs}):
        case=next(c for c in cases if len(c[0])==n)
        for job in jobs:execute(case,job)
    rng=np.random.default_rng(202630)
    ref={}
    for rep in range(3):
        raw=[]
        for i in rng.permutation(len(gs)):
            for j in rng.permutation(len(jobs)):
                rows=execute(cases[i],jobs[j])
                sig=[r[:8]+r[9:] for r in rows]
                if rep==0:ref[i,j]=sig
                else:assert sig==ref[i,j]
                raw.append([i,j,[r[8] for r in rows]])
        write(f'round{rep}.json.gz',raw)
        print('round',rep,len(raw),flush=True)
    stats=Counter();events=[]
    for i,(g,sl,req,crit) in enumerate(cases):
        for j,job in enumerate(jobs):
            orig=d.a.apply
            failures=[]
            def hook(st,led,act,pol,w,G,t):
                out=orig(st,led,act,pol,w,G,t)
                if act:
                    rates=d.a.ar.rates(G[None],w[None],d.a.RES)[0,0]
                    for size,items,common in act[1]:
                        for u,k,level,take,left in items:
                            if (u,k) not in crit or st[0][u].get(k,0):continue
                            cf=act[1][0][0]>rates[u,0]
                            if cf or (not common and size>rates[u,1]):
                                ty='public' if common else ('sic' if cf else 'private')
                                stats[ty]+=1
                                if take<left:stats['nonfinal']+=1
                                failures.append((u,k,t,ty,take,left))
                return out
            with patch.object(d.a,'apply',hook):
                ep=ev.trace_episode_fast(g,sl,m,*job[1:],req)
            assert ep['u_by_t']==[r[5] for r in ref[i,j]]
            assert ep['slot_rx']==[tuple(r[9:15]) for r in ref[i,j]]
            ix={(r['car'],r['obj']):e for r,e in zip(req,ep['req_events'])}
            for u,k,t,*_ in failures:assert t in ix[u,k]['decode_fail_in_t']
            ep.pop('slot_ms')
            events.append(dict(ep,method=job[0],i=i,j=j,failures=failures,objects=[r['obj'] for r in req]))
    write('events.json.gz',events)
    print('verified',stats,flush=True)

if __name__=='__main__':
    l,n,p=d.single()
    with l,n,p:run()
