"""Vectorized radio kernels for fixed-v2 Step 1. No channel-dependent global cache."""
import itertools
from functools import lru_cache
import numpy as np
from . import audit_radio as ar

def lower(x):
    # 24 posterior samples, NumPy quantile(.1,method='lower')
    j=(x.shape[-1]-1)//10
    return np.partition(x,j,axis=-1)[...,j]

@lru_cache(None)
def templates(n,pol,legacy8=False):
    rows=[];ext=[]
    if 'C' in pol:rows.append(np.eye(n+1)[0])
    if pol=='OMA' or 'P' in pol:
        for mask in itertools.product((0,1),repeat=n):
            if not sum(mask) or (pol=='OMA' and sum(mask)!=1):continue
            for a in ([0,.25,.5,.75] if pol=='CPM' else [0]):
                rows.append(np.r_[a,np.array(mask)*(1-a)/sum(mask)])
    if legacy8 and pol=='CPM':
        for mask in range(1,1<<n):
            ids=[i for i in range(n) if mask>>i&1]
            for a in (.5,.75,.85,.90,.95,.97,.985,.99):
                x=np.zeros(n+1);x[0]=a;x[np.add(ids,1)]=(1-a)/len(ids)
                ext.append(x)
    p=np.array(rows)
    allrows=np.vstack((p,ext)) if ext else p
    desc=[('C' if row[0]==1 else 'P' if row[0]==0 else 'M',np.flatnonzero(row[1:]>0).tolist()) for row in allrows]
    r,a,b=np.where((p>0)[:,:,None] & (p>0)[:,None,:] & ~np.eye(n+1,dtype=bool))
    return p,np.array(ext),desc,r,a,b

def private_beams(h,var,p):
    # Same RZF as audit_radio.beams without common beam calculations.
    priv=p[:,1:]; keep=priv>0
    A=h[None]*keep[:,:,None]; AH=A.conj().transpose(0,2,1)
    reg=keep.sum(1)*ar.N/ar.phy.PT/np.maximum(priv.sum(1),1e-12)+(keep@var).ravel()
    reg=np.where(keep.any(1),reg,1.)
    V=AH@np.linalg.inv(A@AH+reg[:,None,None]*np.eye(len(h)))
    V*=np.sqrt(priv[:,None,:])/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-30)
    return V

def search(h,var,S,pol,res,*,legacy8=False):
    n=len(h);pt=ar.phy.PT
    init,ext,desc,r0,a0,b0=templates(n,pol,legacy8)
    if 'C' in pol:
        C=h.conj().T/np.linalg.norm(h,axis=1)
        z=C.sum(1)
        C=np.column_stack([C,z/max(np.linalg.norm(z),1e-20),np.linalg.eigh(C@C.conj().T)[1][:,-1]])
        power=abs(h@C)**2
    if pol=='C':
        W=np.zeros((1,4,n+1),complex); W[0,:,0]=C[:,power.min(0).argmax()]*np.sqrt(pt)
        cap=np.zeros((1,n,2))
        cap[0,:,0]=lower((144*np.log2(1+abs(S@W[0,:,0])**2/ar.N)).T).min()
        return desc,cap,W
    if pol=='OMA':
        ids=np.argmax(init[:,1:],axis=1)
        V=h.conj()/np.linalg.norm(h,axis=1,keepdims=True)*np.sqrt(pt)
        W=np.zeros((n,4,n+1),complex); W[np.arange(n),:,ids+1]=V[ids]
        cap=np.zeros((n,n,2))
        cap[np.arange(n),ids,1]=lower((144*np.log2(1+abs((S*V).sum(-1))**2/ar.N)).T)[ids]
        return desc,cap,W
    def ev(p,final=False):
        V=private_beams(h,var,p)
        W=np.zeros((len(p),4,n+1),complex); W[:,:,1:]=V
        if 'C' in pol and np.any(p[:,0]):
            den=ar.N/pt+(abs(h@V)**2).sum(-1)
            idx=(power/den[:,:,None]).min(1).argmax(1)
            W[:,:,0]=C[:,idx].T*np.sqrt(p[:,0,None])
        W*=np.sqrt(pt)
        R=ar.rates(S,W,res)
        cap=lower(R.transpose(1,2,3,0))
        c=cap[:,:,0].min(1);cap[:,:,0]=c[:,None]
        if final:return desc,cap,W
        ok=R[...,0]>=c[None,:,None]
        b=cap[:,:,1]
        return (c*ok.all(2)+(b*ok*(R[...,1]>=b)).sum(2)).mean(0)
    p=init.copy();val=ev(p)
    for delta in (.2,.1,.05,.025,.0125,.00625,.003125):
        live=p[r0,a0]>delta
        r,a,b=r0[live],a0[live],b0[live]
        if not len(r):continue
        q=p[r].copy();i=np.arange(len(r))
        q[i,a]-=delta;q[i,b]+=delta
        y=ev(q)
        # Strict improvement, preserve original argsort tie convention.
        best=val.copy();np.maximum.at(best,r,y)
        order=np.argsort(y)
        ids=order[(y[order]==best[r[order]])&(y[order]>val[r[order]])]
        if len(ids):
            _,first=np.unique(r[ids],return_index=True)
            win=ids[first]; p[r[win]]=q[win];val=best
    if pol=='CPM':  # continuous refinement is independent of the legacy grid
        ids=np.flatnonzero((p[:,0]>0)&(p[:,0]<1))
        beta=p[ids,1:]/p[ids,1:].sum(1,keepdims=True)
        betas=np.vstack([beta,beta])
        lo=np.full(len(ids),-14.);hi=np.zeros_like(lo)
        for _ in range(14):
            a=lo+(hi-lo)/3;b=hi-(hi-lo)/3
            t=np.exp(np.concatenate((a,b)))[:,None]
            q=np.hstack((1-t,betas*t))
            y=ev(q);u,v=y[:len(ids)],y[len(ids):]
            j=np.arange(len(ids))+(v>u)*len(ids)
            better=y[j]>val[ids]
            p[ids[better]]=q[j[better]];val[ids[better]]=y[j[better]]
            lo=np.where(u<v,a,lo);hi=np.where(u<v,hi,b)
        if len(ext):p=np.vstack((p,ext))
    return ev(p,True)

@lru_cache(None)
def pairs(n):
    return np.array([(a,b) for i,j in itertools.combinations(range(n),2) for a,b in [(i,j),(j,i)]]).T

def noma(h,S,res):
    n=len(h);pt=ar.phy.PT; N=ar.N
    B=h.conj()/np.linalg.norm(h,axis=1,keepdims=True)
    solo=B*np.sqrt(pt)
    c=lower((144*np.log2(1+abs((S*solo).sum(2))**2/N)).T)
    result=[]
    for u in range(n):
        cap=np.zeros((n,2));cap[u,1]=c[u]
        result.append(dict(single=True,strong=u,weak=u,alpha=0.,cap=cap,w=solo[u]))
    if n<2:return result
    w,s=pairs(n);i,j=w[::2],s[::2]
    both=B[i]+B[j];both/=np.maximum(np.linalg.norm(both,axis=1,keepdims=True),1e-20)
    H=h[np.stack((i,j),1)]
    eig=np.linalg.eigh(H.conj().transpose(0,2,1)@H)[1][:,:,-1]
    beams=np.repeat(np.stack((B[i],B[j],both,eig),1),2,axis=0)
    def gains(u):
        return (abs(beams@S[:,u,:].transpose(1,2,0))**2*pt)[:,:,None,:]
    gw,gs=gains(w),gains(s)
    alpha=np.array([.55,.65,.75,.85,.90,.95])
    pw=alpha[:,None];ps=1-pw
    rw=144*np.log2(1+pw*gw/(N+ps*gw))
    rs=144*np.log2(1+pw*gs/(N+ps*gs))
    rp=144*np.log2(1+ps*gs/(N+res*pw*gs))
    cw=lower(np.minimum(rw,rs));cs=lower(rp)
    ok=(rw>=cw[...,None])&(rs>=cw[...,None])
    good=(cw[...,None]*ok+cs[...,None]*ok*(rp>=cs[...,None])).mean(-1)
    best=good.max(-1).argmax(-1)
    caps=np.zeros((len(w),len(alpha),n,2))
    for k,(u,v,b) in enumerate(zip(w.tolist(),s.tolist(),best.tolist())):
        caps[k,:,u,0]=caps[k,:,v,0]=cw[k,b]
        caps[k,:,v,1]=cs[k,b]
        beam=beams[k,b]*np.sqrt(pt)
        for a,cap in zip(alpha,caps[k]):
            result.append(dict(single=False,strong=v,weak=u,alpha=a,cap=cap,w=beam))
    return result

