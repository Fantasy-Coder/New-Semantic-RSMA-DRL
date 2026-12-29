from functools import lru_cache
import csv,time
import numpy as np
from .evaluate import phy,channel,actions,episode,Path,threadpool_limits
from .ppo_data import read
N=180000*10**(-19.7)
@lru_cache(None)
def codes(n,pol):
    return [(a,ids,f) for a in (1,0,.25,.5,.75) if ('C' if a==1 else 'P' if not a else 'M') in pol
            for mask in ([0] if a==1 else range(1,2**n))
            for ids in [[i for i in range(n) if mask>>i&1]]
            for f in [-1]+(ids if len(ids)>1 else [])]

def beams(H,configs):
    n=len(H)
    W=np.zeros((len(configs),4,n+1),complex)
    cache={}
    alphas=np.array([a for a,_,_ in configs])
    for b,(a,ids,f) in enumerate(configs):
        if not ids:continue
        key=a,tuple(ids)
        if key not in cache:
            p=phy.PT*(1-a)
            V=np.zeros((4,n+1),complex)
            V[:,np.add(ids,1)]=np.array(phy.build_rzf(H[ids],p,N)).T*np.sqrt(p/len(ids))
            cache[key]=V
        W[b]=cache[key]
        if f>=0:
            W[b]*=np.sqrt(len(ids)/(len(ids)+1))
            W[b,:,f+1]*=np.sqrt(2)
    private=(abs(H@W[:,:,1:])**2).sum(2)
    if alphas.any():
        cols=[phy.unit(h.conj()) for h in H]
        A=np.stack(cols,axis=1)
        if np.linalg.norm(sum(cols))>1e-12:cols.append(phy.unit(sum(cols)))
        if n>1:cols.append(np.linalg.eigh(A@A.conj().T)[1][:,-1])
        C=np.stack(cols)
        idx=np.argmax(np.min(abs(H@C.T)**2/(N+private[:,:,None]),axis=1),axis=1)
        W[:,:,0]=C[idx]*np.sqrt(phy.PT*alphas[:,None])
    r=abs(H@W)**2
    sig=np.diagonal(r[:,:,1:],axis1=1,axis2=2)
    rates=144*np.log2(1+np.stack([r[:,:,0]/(N+private),sig/(N+np.maximum(private-sig,0))],2))
    return [('C' if a==1 else 'P' if not a else 'M',ids,rates[i],W[i],f>=0) for i,(a,ids,f) in enumerate(configs)]

def decide(g,state,H,err,pol,configs):
    back=(.95,[.95,.1]) if err else (1,[1,1])
    return max(actions(g,state,beams(H,configs),pol,True,True,*back),key=lambda x:x[0],default=None)
def fast(g,state,H,err,t,pol):
    return decide(g,state,H,err,pol,codes(len(g),pol))
def seq(g,err):
    return [(h if err else v,v) for h,v in channel(g,.1,np.random.default_rng([84,g[0]['sc'],g[0]['fr']]))]
def verify():
    model,groups=read('test')
    ref=list(csv.DictReader(Path(__file__).with_name('evaluation_test.csv').open()))
    count=0
    for err in [0,.1]:
        for tag in 'AF':
            rows=[r for g in groups for r in episode(g,seq(g,err),tag,err,model,fast)]
            old=[r for r in ref if r['tag']==tag and float(r['err'])==err]
            assert len(rows)==len(old)==250
            for r,q in zip(rows,old):
                for k in r:
                    if k not in ('tag','ms'):assert abs(float(q[k])-r[k])<1e-12,(q,r,k)
            count+=len(rows)
            print('PASS',err,tag,count,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):verify()
