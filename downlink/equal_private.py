"""Paired private-share projection and exploration on frozen Common states."""
import json
import numpy as np
import torch
from unittest.mock import patch
from threadpoolctl import threadpool_limits
from scipy.stats import t as student
from .hppo_gae import a,observe,Policy,reference,utility,TRAIN
from .step2b import power
from .step2a_kernels import lower

OUT=a.OUT/'equal_private'
def equal(p):
    x=p.copy()
    use=p[:,1:]>0
    x[:,1:]=use*(p[:,1:].sum(1)/use.sum(1).clip(1))[:,None]
    return x

@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    model,gs=a.data()
    assert len(gs)==105 and not set(TRAIN)&{g[0]['sc'] for g in gs}
    rows=[];nets=[]
    for seed in range(3):
        torch.manual_seed(seed);nets.append(Policy().eval())
    torch.manual_seed(2026)
    for g in gs:
        a.encode(model,g);tab=reference(g);state=a.empty(g);led={}
        for t,(H,G,post) in enumerate(a.slots(g)):
            x=observe(g,state,H,t)
            if x is None:continue
            start=utility(tab,state[0])
            c,w=a.fast(g,H,post,t,'CPM',legacy8=False)
            h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            def radio(p):
                W=a.ar.beams(h,var,p,True)
                cap=lower(a.ar.rates(S,W,a.RES).transpose(1,2,3,0))
                cap[:,:,0]=cap[:,:,0].min(1)[:,None]
                return W,cap
            def score(act,W):
                if not act:return None
                s,_,st=a.apply(state,led,act,'CPM',W[act[2]],G,t)
                return [100*(utility(tab,s[0])-start),int(st.get('sent_c',0)>0 and st.get('sent_p',0)>0),act[3][-1]]
            bc=a.select(g,state,'C',c)
            C=score(bc,w)
            orig=score(a.select(g,state,'CPM',c),w)
            p=(abs(w)**2).sum(1)/a.PT
            we,cap=radio(equal(p))
            ce=[(m,u,cap[i],i) if len(u)>1 else c[i] for i,(m,u,_,_) in enumerate(c)]
            for i,(_,u,_,_) in enumerate(c):
                if len(u)<=1:we[i]=w[i]
            eq=score(a.select(g,state,'CPM',ce),we)
            # Common random numbers: identical mode, subset and alpha in both arms.
            probes=[]
            for net in nets:
                j,z,_,_=net(x[None].expand(12,-1,-1))
                for k,v in zip(j.tolist(),z.numpy()):
                    if k:probes.append((*power(k,v,len(g)),'P' if k<=31 else 'M'))
            pp=np.stack([q[0] for q in probes])
            W,R=radio(np.vstack([pp,equal(pp)]))
            trials=[]
            orders=a.ref.build_orders_v2(g,*state,(1,2),'nofb_rel')
            with patch.object(a.ref,'build_orders_v2',lambda *args:orders):
                for i,(_,u,m) in enumerate(probes):
                    def one(k):return score(a.select(g,state,'CPM',[(m,u,R[k],k)]),W)
                    b=one(i);e=one(i+len(pp))
                    if len(u)==1:assert b==e
                    trials.append([m,len(u),b,e])
            rows.append(dict(sc=g[0]['sc'],fr=g[0]['fr'],t=t,C=C,orig=orig,eq=eq,trials=trials))
            state,led,_=a.apply(state,led,bc,'CPM',w[bc[2]],G,t)
            if len(rows)%100==0:print(len(rows),flush=True)
    assert len(rows)==509
    (OUT/'states.json').write_text(json.dumps(rows,default=lambda v:v.item()))
    summarize(rows)

def summarize(rows):
    out={}
    for mode in ['search','M','P','M_multi']:
        data=[]
        for r in rows:
            c=r['C'][0]
            pairs=[(r['orig'],r['eq'])] if mode=='search' else [(b,e) for m,n,b,e in r['trials'] if m==mode[0] and (mode!='M_multi' or n>1)]
            for pair in pairs:
                data.append([r['sc']]+[v for q in pair for v in [(q or r['C'])[0],int(bool(q and q[0]>c+1e-10)),int(q is None),q[1] if q else 0]])
        z=np.array(data);d=np.stack([z[z[:,0]==sc,1:].mean(0) for sc in np.unique(z[:,0])])
        diff=d[:,4:]-d[:,:4];avg=diff.mean(0);half=student.ppf(.975,len(d)-1)*diff.std(0,ddof=1)/np.sqrt(len(d))
        out[mode]=dict(n=len(z),mean=z[:,1:].mean(0).tolist(),paired=np.stack([avg,avg-half,avg+half]).tolist())
        print(mode,len(z),z[:,1:].mean(0).round(6),np.stack([avg,avg-half,avg+half]).round(6))
    (OUT/'summary.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):run()
