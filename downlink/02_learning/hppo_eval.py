"""Paired CPU comparison; no fitting or policy selection."""
import json,time,sys
from unittest.mock import patch
import numpy as np
from scipy.stats import t as student
import torch
from threadpoolctl import threadpool_limits
from . import step2a as a
from .driving_objective import reference, utility
from .hppo_pilot import Policy,OUT,observe,decide,TRAIN
LEGACY='--legacy8' in sys.argv
RESULT=OUT if LEGACY else OUT/'continuous'

@torch.inference_mode()
def evaluate(g,draws,tag,model,agent,r):
    state=a.empty(g);ledger={};out=[];pol=a.TAGS.get(tag,'CPM')
    table=None
    for t,(H,G,post) in enumerate(draws):
        start=time.perf_counter_ns()
        if not t:a.encode(model,g)
        front=time.perf_counter_ns()
        act=beam=None;back=0;mode='idle'
        if agent is not None:
            x=observe(g,state,H,t)
            active=x is not None
            if active:
                idx,m,_,_=agent(x[None],greedy=True)
                j=idx.item()
                act,beam,back,mode=decide(g,state,H,post,t,j,m[0].numpy())
        else:
            active=any(o['base'][j]>o['base'][d.get(k,0)] and o['rel']>0
                for s,d in zip(g,state[0]) for k,o in s['o'].items() for j in (1,2) if j>d.get(k,0))
            if active:
                cand,W=a.fast(g,H,post,t,pol,legacy8=LEGACY)
                act=a.select(g,state,pol,cand)
                if act:
                    beam=W[act[2]] if pol=='N' else W[act[2]].copy()
                    mode='N' if pol=='N' else act[3][-1]
        payload=a.wire(g,act)
        end=time.perf_counter_ns()
        if act and pol!='N':assert np.isclose((abs(beam)**2).sum(),a.PT)
        state,ledger,st=a.apply(state,ledger,act,pol,beam,G,t)
        if table is None:table=reference(g)
        pairs=[a.ref.score_std_and_near15(s,d) for s,d in zip(g,state[0])]
        y=np.mean([p[0] for p in pairs]);near=[p[1] for p in pairs if p[1] is not None]
        if agent is None and LEGACY:assert abs(y-r['MA'][tag]['slot_mean'][t])<1e-12,(tag,t,y)
        out.append(dict(sc=r['sc'],fr=r['fr'],slot=t+1,tag=tag,active=int(active),tx=int(bool(act)),
            mode=mode if act else 'idle',fallback=back,ms=(end-start)/1e6,front=(front-start)/1e6,
            pc=float((abs(beam[:,0])**2).sum()/a.PT) if act else None,stats=st,driving=utility(table,state[0]),iou=y,near=np.mean(near) if near else None,c=st.get('eff_c',0),p=st.get('eff_p',0)))
    return out

def main():
    RESULT.mkdir(exist_ok=True)
    model,groups=a.data();raw=a.reference_rows()
    assert not set(TRAIN).intersection(g[0]['sc'] for g in groups)
    a.front_check(model,groups)
    cases=[(g,a.slots(g),r) for g,r in zip(groups,raw,strict=True)]
    agents={'RSMA':None}
    for k in ('hppo',):
        for i in range(3):
            agent=Policy();agent.load_state_dict(torch.load(OUT/f'{k}{i}.pt',weights_only=True,map_location='cpu'))
            agents[k+str(i)]=agent.eval()
    for n in sorted(set(len(g) for g in groups)):
        g,draws,r=next(x for x in cases if len(x[0])==n)
        for tag,agent in agents.items():evaluate(g,draws,tag,model,agent,r)
    rng=np.random.default_rng(236);rows=[]
    for rep in range(3):
        for i in rng.permutation(len(cases)):
            g,draws,r=cases[i]
            for tag in rng.permutation(list(agents)):
                rows.extend(dict(rep=rep,**z) for z in evaluate(g,draws,tag,model,agents[tag],r))
        print('timed',rep+1,flush=True)
        (RESULT/f'round{rep}.json').write_text(json.dumps([r for r in rows if r['rep']==rep],default=lambda v:v.item()))
    summarize(rows)

def summarize(rows):
    summary={};scenes={}
    for tag in ['RSMA','hppo0','hppo1','hppo2']:
        z=[r for r in rows if r['tag']==tag]
        first=[r for r in z if not r['rep']]
        assert len(first)==525
        for rep in (1,2):
            def sig(i):
                return {(r['sc'],r['fr'],r['slot']):(r['iou'],r['driving'],r['stats']) for r in z if r['rep']==i}
            assert sig(rep)==sig(0)
        def ms(data):return np.percentile([r['ms'] for r in data],[50,95]).tolist()
        def total(k):return int(sum(r['stats'].get(k,0) for r in first))
        def share(k):return 100*total(k+'_c')/(total(k+'_c')+total(k+'_p'))
        scenes[tag]=np.array([[100*np.mean([r[k] for r in first if r['sc']==sc]) for k in ('driving','iou')] for sc in sorted({r['sc'] for r in first})])
        modes=[sum(r['mode']==m for r in first) for m in ['C','P','M','idle']]
        summary[tag]=dict(utility_iou=scenes[tag].mean(0).tolist(),near=100*np.mean([r['near'] for r in first if r['near'] is not None]),
            active=ms([r for r in z if r['active']]),all=ms(z),first=ms([r for r in z if r['slot']==1]),
            modes=modes,fallback=sum(r['fallback'] for r in first),power=100*np.mean([r['pc'] for r in first if r['tx']]),
            sent=share('sent'),eff=share('eff'),same=total('cross_same'),diff=total('cross_diff'),
            actual_both=sum(r['stats'].get('sent_c',0)>0 and r['stats'].get('sent_p',0)>0 for r in first))
        print(tag,summary[tag])
    d=np.mean([scenes['hppo'+str(i)] for i in range(3)],axis=0)-scenes['RSMA']
    h=student.ppf(.975,20)*d.std(0,ddof=1)/np.sqrt(21)
    summary['paired']=[v.tolist() for v in (d.mean(0),d.mean(0)-h,d.mean(0)+h)]
    print(summary['paired'])
    (RESULT/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
