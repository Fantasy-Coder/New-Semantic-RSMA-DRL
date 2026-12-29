"""Paired CPU comparison; no fitting or policy selection."""
import json,time,sys
from unittest.mock import patch
import numpy as np
from scipy.stats import t as student
import torch
from threadpoolctl import threadpool_limits
from . import step2a as a
from .driving_objective import reference, utility
from .step2b import Agent,OUT,features,decide,TRAIN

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
            x=features(g,state,H,t)
            active=x is not None
            if active:
                l,m,_=agent(x[None])
                j=int(l.argmax())
                act,beam,back,mode=decide(g,state,H,post,t,j,m[0].numpy())
        else:
            active=any(o['base'][j]>o['base'][d.get(k,0)] and o['rel']>0
                for s,d in zip(g,state[0]) for k,o in s['o'].items() for j in (1,2) if j>d.get(k,0))
            if active:
                cand,W=a.fast(g,H,post,t,pol,legacy8=True)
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
        if agent is None:assert abs(y-r['MA'][tag]['slot_mean'][t])<1e-12,(tag,t,y)
        out.append(dict(sc=r['sc'],fr=r['fr'],slot=t+1,tag=tag,active=int(active),tx=int(bool(act)),
            mode=mode if act else 'idle',fallback=back,ms=(end-start)/1e6,front=(front-start)/1e6,
            driving=utility(table,state[0]),iou=y,near=np.mean(near) if near else None,c=st.get('eff_c',0),p=st.get('eff_p',0)))
    return out

def summarize(rows):
    summary={};scene={}
    for tag in list(a.TAGS)+[f'{k}{i}' for k in ['bc','ppo'] for i in range(3)]:
        z=[r for r in rows if r['tag']==tag]; first=[r for r in z if r['rep']==0]
        def quant(y):return np.percentile([r['ms'] for r in y],[50,95]).round(4).tolist()
        active=[r for r in z if r['active']]
        assert len(z)==1575
        sig=lambda r: (r['sc'],r['fr'],r['slot'],r['mode'],r['driving'],r['iou'],r['c'],r['p'])
        assert all(sorted(map(sig,first))==sorted(sig(r) for r in z if r['rep']==i) for i in (1,2))
        scene[tag]=np.array([100*np.mean([r['iou'] for r in first if r['sc']==s]) for s in sorted({r['sc'] for r in first})])
        s=dict(driving=100*np.mean([r['driving'] for r in first]),iou=scene[tag].mean(),near=100*np.mean([r['near'] for r in first if r['near'] is not None]),
             all=quant(z),active=quant(active),first=quant([r for r in z if r['slot']==1]),
             later=quant([r for r in active if r['slot']>1]),fallback=100*sum(r['fallback'] for r in active)/len(active),
             sub1=100*np.mean([r['ms']<=1 for r in active]),mixed=sum(r['mode']=='M' for r in first),
             complete_c_share=sum(r['c'] for r in first)/sum(r['c']+r['p'] for r in first))
        summary[tag]=s
        print(tag,round(s['iou'],4),round(s['near'],3),s['active'],s['first'],s['later'],round(s['fallback'],1),s['mixed'],flush=True)
    for k in ('bc','ppo'):
        scene[k]=np.mean([scene[k+str(i)] for i in range(3)],axis=0)
        summary[k]={key:np.mean([summary[k+str(i)][key] for i in range(3)],axis=0).tolist() for key in summary[k+'0']}
        summary[k]['seed_std']=np.std([summary[k+str(i)]['iou'] for i in range(3)],ddof=1)
    diffs={}
    for k in ('bc','ppo','RSMA'):
        for b in ('Common','Switch','RSMA','bc','NOMA-2U'):
            if k==b:continue
            d=scene[k]-scene[b];h=student.ppf(.975,20)*d.std(ddof=1)/np.sqrt(len(d))
            diffs[k+'-'+b]=[d.mean(),d.mean()-h,d.mean()+h,int(sum(d>0))]
    # Paired scene effects for the primary utility, seed-averaged before inference.
    def by_scene(tag):
        z=[r for r in rows if r['rep']==0 and r['tag']==tag]
        return np.array([100*np.mean([r['driving'] for r in z if r['sc']==sc])
                         for sc in sorted({r['sc'] for r in z})])
    u={'RSMA':by_scene('RSMA')}
    for tag in ('bc','ppo'):
        u[tag]=np.mean([by_scene(tag+str(i)) for i in range(3)],axis=0)
    for tag,base in [('bc','RSMA'),('ppo','RSMA'),('ppo','bc')]:
        d=u[tag]-u[base]
        h=student.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        diffs['driving_'+tag+'-'+base]=[d.mean(),d.mean()-h,d.mean()+h,int(sum(d>0))]
    (OUT/'summary.json').write_text(json.dumps(dict(metrics=summary,paired=diffs),indent=2))

def main():
    model,groups=a.data();raw=a.reference_rows()
    assert not set(TRAIN).intersection(g[0]['sc'] for g in groups)
    a.front_check(model,groups)
    cases=[(g,a.slots(g),r) for g,r in zip(groups,raw,strict=True)]
    agents=dict.fromkeys(a.TAGS)
    for k in ('bc','ppo'):
        for i in range(3):
            agent=Agent();agent.load_state_dict(torch.load(OUT/f'{k}{i}.pt',weights_only=True,map_location='cpu'))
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
        (OUT/f'round{rep}.json').write_text(json.dumps([r for r in rows if r['rep']==rep]))
    summarize(rows)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
