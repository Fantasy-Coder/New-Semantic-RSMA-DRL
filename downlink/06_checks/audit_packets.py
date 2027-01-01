"""Second pass: same train snapshots, finite messages, natural reuse, full IoU."""
from .audit_radio import demand,requests,plan,rates,channel,OUT,score
from .final_probe import actions,step
from threadpoolctl import threadpool_limits
import numpy as np,json

def run(g,e):
    sc,t=g[0]['sc'],g[0]['fr']
    policies={'Common':'C','SDMA':'P','Switch':'CP','RSMA':'CPM','noFeedback':'CPM'}
    states={k:([{} for _ in g],[{} for _ in g]) for k in policies}
    result=[]
    for slot,(H,G) in enumerate(channel(g,e,np.random.default_rng([84,sc,t]))):
        p,v,cap,W=plan(g,H,e,[73,sc,t] if not slot else [73,sc,t,slot],refine=True)
        actual=rates(G[None],W)[0]
        cand=[]
        for i,powr in enumerate(p):
            ids=np.flatnonzero(powr[1:]>0).tolist()
            mode='C' if not ids else ('P' if powr[0]==0 else 'M')
            cand.append((mode,ids,cap[i],i,False))
        # No target labels or actual channel passed to the selector.
        for tag,pol in policies.items():
            if tag in ('Common','noFeedback'):requests_fast(g,'base' if tag=='noFeedback' else 'feedback')
            state=states[tag]
            act=max(actions(g,state,cand,pol,True,True,1,[1,1]),key=lambda x:x[0],default=None)
            r=dict(sc=sc,t=t,e=e,slot=slot,tag=tag,mode='idle',alpha=None,split=False,bits=0)
            if act:
                _,pack,i,flags=act
                for size,items in pack:
                    chunks={(k,j,left):take for u,k,j,take,left in items}
                    assert sum(b+48 for b in chunks.values())==size
                r.update(mode=cand[i][0],alpha=p[i,0],split=flags[1],bits=sum(x[0] for x in pack))
                states[tag]=step(state,(None,pack,actual[i],flags),True)
            r['iou']=[score(s,d) for s,d in zip(g,states[tag][0])]
            if not slot and tag in ('Switch','RSMA'):
                ix=max((i for i,x in enumerate(cand) if x[0] in pol),key=lambda i:v[i])
                ok=actual[ix,:,0]>=cap[ix,:,0]
                r['independent']=cap[ix,0,0]*ok.all()+(cap[ix,:,1]*ok*(actual[ix,:,1]>=cap[ix,:,1])).sum()
                r['alpha_ind']=p[ix,0]
            result.append(r)
    return result

def requests_fast(g,name):
    for s in g:
        for o in s['o'].values():o['ET']=o[name]*o['rel']

if __name__=='__main__':
    with threadpool_limits(1):
        groups=demand()
        with (OUT/'packets.jsonl').open('w') as f:
            for i,g in enumerate(groups):
                for e in (0,.02,.1):
                    for r in run(g,e):print(json.dumps(r),file=f)
                f.flush()
                if i%15==0:print(i,flush=True)
