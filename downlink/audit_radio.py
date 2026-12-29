"""Receiver-specific demand and matched physical probe. All inputs from train."""
import json,itertools
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from .joint_screen import ROOT,score,channel,phy
from .ppo_data import read
from threadpoolctl import threadpool_limits
OUT=Path(__file__).parent/'audit'
FIT={15,26,39}
def demand():
    m=json.loads((ROOT/'tmp_motion_audit.json').read_text())
    groups=read('train')[1]
    X=[];Y=[]; obs=[];train=[]
    for g in groups:
        key=str(g[0]['sc'])+'/'+str(g[0]['fr'])
        for s,i in zip(g,m[key],strict=True):
            s['car']=i
            if 'fix/'+key+'/'+i in m:s['xy']=np.array(m['fix/'+key+'/'+i])
            ch=dict.fromkeys(s['o'],1)
            for k,o in s['o'].items():
                d,v=m[key+'/'+i+'/'+str(k)]
                v=np.zeros(2) if v is None else np.array(v)
                t=np.clip(-np.dot(d,v)/max(v@v,1e-9),0,2)
                r=np.linalg.norm(d+t*v)
                o['rel']=max(0.,1-r/30)
                o['bin']=int(np.searchsorted([1,3,5,10,20,50],o['f'][6],side='right'))
                X.append(o['f'][:6]+[o['bin']])
                train.append(s['sc'] in FIT)
                if train[-1]:
                    y=np.array([score(s,ch|{k:j}) for j in range(3)])
                    Y.append(y-y[0])
                obs.append(o)
    for name,n in [('base',6),('feedback',7)]:
        x=np.array(X)[:,:n]
        model=ExtraTreesRegressor(n_estimators=40,min_samples_leaf=8,random_state=0).fit(x[train],Y)
        for o,y in zip(obs,model.predict(x)):o[name]=y
    return [g for g in groups if g[0]['sc'] not in FIT]

def requests(g,name='feedback'):
    users=[]; union={}
    for s in g:
        x={}; rows=[]
        for k,o in s['o'].items():
            o['ET']=o[name]*o['rel']
            j=int(np.argmax(o['ET']))
            if not j:continue
            b=o['c'][j]+48
            x[k]=j
            union.setdefault((k,j),[]).append(b)
            rows.append([k,j,b,round(o['rel'],4),o['bin'],round(o['ET'][j],7)])
        users.append(dict(car=s['car'],bits=sum(z[2] for z in rows),feedback_bits=20*len(s['o']) if name=='feedback' else 0,
                          local=score(s,{}),all_requested=score(s,x),records=rows))
    return dict(users=users,total=sum(a[0] for a in union.values()),exclusive=sum(a[0] for a in union.values() if len(a)==1))

N=180000*10**((-174+7-30)/10)
def posterior(g,H,e,rng):
    xy=np.array([s['xy'] for s in g])
    gain=np.array([10**(-phy.pl_umi_db(np.linalg.norm(p),True)/20) for p in xy])[:,None]
    mu=gain*np.array([phy.steering(np.arctan2(y,x)) for x,y in xy])*4/np.sqrt(5)
    mean=mu+np.sqrt(1-e)/(1+4*e)*(H-np.sqrt(1-e)*mu)
    var=gain**2*e/(1+4*e)
    shape=(24,*H.shape)
    samples=mean+np.sqrt(var/2)*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))
    return mean,var,samples if e else H[None]

def beams(h,var,p,robust):
    # p: candidate x (common, private 1..K), sum=1
    k=len(h); priv=p[:,1:]
    keep=priv>0
    A=h[None]*keep[:,:,None]
    # Standard K_s N/Pp, plus sum of scheduled conditional variances.
    reg=keep.sum(1)*N/phy.PT/np.maximum(priv.sum(1),1e-12)+robust*(keep@var).ravel()
    reg=np.where(keep.any(1),reg,1.)
    AH=A.conj().transpose(0,2,1)
    V=AH@np.linalg.inv(A@AH+reg[:,None,None]*np.eye(k))
    V*=np.sqrt(priv[:,None,:])/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-30)
    C=h.conj().T/np.linalg.norm(h,axis=1)
    z=C.sum(1); C=np.column_stack([C,z/max(np.linalg.norm(z),1e-20),np.linalg.eigh(C@C.conj().T)[1][:,-1]])
    eff=N/phy.PT+(abs(h@V)**2).sum(-1)
    idx=(abs(h@C)**2/eff[:,:,None]).min(1).argmax(1)
    W=np.concatenate([C[:,idx].T[:,:,None]*np.sqrt(p[:,0,None,None]),V],axis=2)*np.sqrt(phy.PT)
    assert np.allclose((abs(W)**2).sum((1,2)),phy.PT)
    return W

def rates(H,W,residual=0.):
    r=abs(H[:,None]@W[None])**2
    z=r[...,1:].sum(-1); sig=np.diagonal(r[...,1:],axis1=-2,axis2=-1)
    return 144*np.log2(1+np.concatenate([r[...,:1]/(N+z[...,None]),(sig/(N+np.maximum(z-sig,0)+residual*r[...,0]))[...,None]],-1))

def plan(g,H,e,seed,robust=True,refine=False,floor=0.,residual=0.):
    h,var,S=posterior(g,H,e,np.random.default_rng(seed))
    k=len(g)
    def evaluate(p):
        W=beams(h if robust else H,var,p,robust)
        R=rates(S,W,residual)
        cap=np.quantile(R,.1,axis=0,method='lower')
        c=cap[:,0,0]=cap[:,:,0].min(1)
        cap[:,:,0]=c[:,None]
        ok=R[...,0]>=c[None,:,None]
        b=cap[:,:,1]
        val=(c*ok.all(2)+(b*ok*(R[...,1]>=b)).sum(2)).mean(0)
        if floor:
            val[(p[:,0]<1)&(p[:,0]>1-floor+1e-12)]=-np.inf
        return val,cap,W
    start=[np.eye(k+1)[0]]
    for mask in itertools.product([0,1],repeat=k):
        if not sum(mask):continue
        for a in [0,.25,.5,.75]:
            start.append(np.r_[a,np.array(mask)*(1-a)/sum(mask)])
    p=np.array(start); val,_,_=evaluate(p)
    initial=val.copy()
    # continuous simplex pattern search, keep each private support and pure modes
    for delta in [.2,.1,.05,.025,.0125,.00625,.003125]:
        i,j=np.where((p>delta)&((p>0).sum(1)[:,None]>1))
        src,dst=np.where(p[i]>0); sel=j[src]!=dst
        r=i[src[sel]]; a=j[src[sel]]; b=dst[sel]
        q=p[r].copy(); ix=np.arange(len(r))
        q[ix,a]-=delta;q[ix,b]+=delta
        y,_,_=evaluate(q)
        for t in np.argsort(y):
            if y[t]>val[r[t]]:p[r[t]]=q[t];val[r[t]]=y[t]
    assert (val>=initial-1e-6).all() and np.allclose(p.sum(1),1)
    if refine:
        # Continuous bounded search along every mixed ray, log private fraction.
        # Preserve the previous feasible solution despite non-unimodal rates.
        ids=np.flatnonzero((p[:,0]>0)&(p[:,0]<1))
        beta=p[ids,1:]/p[ids,1:].sum(1,keepdims=True)
        lo=np.full(len(ids),-14.); hi=np.zeros_like(lo)
        if floor:
            lo[:]=np.log(floor)
            edge=np.column_stack([np.full(len(ids),1-floor),beta*floor])
            z,_,_=evaluate(edge)
            better=z>val[ids]
            p[ids[better]]=edge[better]
            val[ids[better]]=z[better]
        for _ in range(14):
            a=lo+(hi-lo)/3; b=hi-(hi-lo)/3
            t=np.exp(np.r_[a,b])[:,None]
            q=np.hstack([1-t,np.vstack([beta,beta])*t])
            y,_,_=evaluate(q)
            u,v=np.split(y,2)
            j=np.arange(len(ids))+(v>u)*len(ids)
            better=y[j]>val[ids]
            p[ids[better]]=q[j[better]]
            val[ids[better]]=y[j[better]]
            lo=np.where(u<v,a,lo);hi=np.where(u<v,hi,b)
    val,cap,W=evaluate(p)
    return p,val,cap,W

def main():
    OUT.mkdir(exist_ok=True); data=[]; radio=[]
    for g in demand():
        sc,t=g[0]['sc'],g[0]['fr']
        data.append(dict(sc=sc,t=t,base=requests(g,'base'),feedback=requests(g)))
        for e in (0,.02,.04,.06,.08,.1):
            H,G=next(channel(g,e,np.random.default_rng([84,sc,t])))
            for robust in ([True,False] if e==.1 else [True]):
                p,v,cap,W=plan(g,H,e,[73,sc,t],robust)
                actual=rates(G[None],W)[0]
                ok=actual[:,:,0]>=cap[:,:,0]
                good=cap[:,0,0]*ok.all(1)+(cap[:,:,1]*ok*(actual[:,:,1]>=cap[:,:,1])).sum(1)
                masks=[p[:,0]==1,p[:,0]==0,(p[:,0]==1)|(p[:,0]==0),p[:,0]>=0]
                picks=[int(np.argmax(np.where(mask,v,-1))) for mask in masks]
                radio.append(dict(sc=sc,t=t,e=e,robust=robust,good=good[picks].tolist(),expected=v[picks].tolist(),power=p[picks[-1]].tolist()))
    for key,d in [('requests',data),('physical',radio)]:
        (OUT/(key+'.json')).write_text(json.dumps(d))
    for name in ('base','feedback'):
        users=[u for d in data for u in d[name]['users']]
        print(name,len(users),np.mean([[len(u['records']),u['bits'],u['feedback_bits'],u['local'],u['all_requested']] for u in users],0),np.mean([[d[name]['total'],d[name]['exclusive']] for d in data],0))
    for e in (0,.02,.04,.06,.08,.1,-1):
        z=[r for r in radio if r['e']==abs(e if e>=0 else .1) and r['robust']==(e>=0)]
        print(e,len(z),np.mean([r['good'] for r in z],0),sum(0<r['power'][0]<1 for r in z),np.mean([r['expected'] for r in z],0))
if __name__=='__main__':
    with threadpool_limits(1):main()
