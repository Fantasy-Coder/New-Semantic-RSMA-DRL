"""Train-only matched first-slot sensitivity, no changes to deployed configuration."""
from unittest.mock import patch
import numpy as np,json
from scipy.stats import t
from threadpoolctl import threadpool_limits
from . import audit_radio as ar
from .joint_screen import phy
from .ppo_data import read

def draw(g,seed,mix,fc):
    xy=np.array([s['xy'] for s in g])
    d=np.linalg.norm(xy,axis=1)
    env=np.random.default_rng([901,*seed])
    los=env.random(len(g))<np.minimum(1,18/d+(1-18/d)*np.exp(-d/36)) if mix else np.ones(len(g),bool)
    shadow=env.normal(size=len(g))*np.where(los,4,7.82) if mix else 0
    ds=np.maximum(10,d) if mix else d
    r=np.hypot(ds,8.5)
    bp=4*9*.5*fc*1e9/3e8
    pl=32.4+21*np.log10(r)+20*np.log10(fc)+np.where(ds>bp,19*np.log10(r/np.hypot(bp,8.5)),0)
    loss=np.where(los,pl,np.maximum(pl,35.3*np.log10(r)+22.4+21.3*np.log10(fc)))+shadow
    gain=10**(-loss[:,None]/20)
    K=4*los[:,None]
    mu=gain*np.sqrt(K/(1+K))*np.array([2*phy.steering(np.arctan2(y,x)) for x,y in xy])
    var=gain**2/(1+K)
    rng=np.random.default_rng([84,*seed])
    def z():return (rng.standard_normal(mu.shape)+1j*rng.standard_normal(mu.shape))/np.sqrt(2)
    G=mu+np.sqrt(var)*(.98*z()+np.sqrt(1-.98**2)*z())
    H=np.sqrt(.98)*G+np.sqrt(.02)*gain*z()
    def post(group,h,e,rng):
        den=(1-e)*var+e*gain**2
        m=mu+np.sqrt(1-e)*var/den*(h-np.sqrt(1-e)*mu)
        v=var*e*gain**2/den
        shape=(24,*mu.shape)
        return m,v,m+np.sqrt(v/2)*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))
    return H,G,post,los,d

def main():
    groups=[g for g in read('train')[1] if g[0]['sc'] not in ar.FIT]
    assert len(groups)==105
    logs=[]
    for name,pt,fc,mix in [('scaledLOS',.126*.018,5.9,False),('scaledMix',.126*.018,5.9,True),('microMix',10**(-.6)*.009,4,True)]:
        snr=[];nlos=near=0
        with patch.object(phy,'PT',pt),patch.object(ar,'N',180000*10**(-19.5)):
            for g in groups:
                seed=[g[0]['sc'],g[0]['fr']]
                H,G,post,los,d=draw(g,seed,mix,fc)
                if not mix:
                    he,gt=next(ar.channel(g,.02,np.random.default_rng([84,*seed])))
                    assert np.allclose(he,H,atol=1e-16) and np.allclose(gt,G,atol=1e-16)
                snr.extend(10*np.log10(pt*np.linalg.norm(G,axis=1)**2/ar.N))
                nlos+=int(sum(~los));near+=int(sum(d<10))
                for res in [0.,1e-4,1e-3]:
                    with patch.object(ar,'posterior',post):
                        p,v,c,W=ar.plan(g,H,.02,[73,*seed],refine=True,residual=res)
                    a=ar.rates(G[None],W,res)[0]
                    ok=a[:,:,0]>=c[:,:,0]
                    x=c[:,0,0]*ok.all(1)
                    y=(c[:,:,1]*ok*(a[:,:,1]>=c[:,:,1])).sum(1)
                    alpha=p[:,0]
                    ids=[np.where(m,v,-np.inf).argmax() for m in [alpha==1,alpha==0,(alpha==1)|(alpha==0),alpha>=0]]
                    i=ids[-1]
                    logs.append(dict(case=name,seed=seed,res=res,bits=(x+y)[ids].tolist(),alpha=alpha[i],common=x[i],private=y[i]))
        print(name,'mW',pt*1000,'snr',np.percentile(snr,[10,50,90]).round(2),'NLOS',nlos,'d<10',near,flush=True)
        for res in [0.,1e-4,1e-3]:
            z=[r for r in logs if r['case']==name and r['res']==res]
            b=np.array([r['bits'] for r in z])
            delta=(b[:,3]-b[:,2]).reshape(21,5).mean(1)
            h=t.ppf(.975,20)*delta.std(ddof=1)/np.sqrt(21)
            al=[r['alpha'] for r in z if 0<r['alpha']<1]
            print(res,b.mean(0).round(2),'gain%,CI bits',np.round([100*(b[:,3].mean()/b[:,2].mean()-1),delta.mean()-h,delta.mean()+h],2),'mixed',len(al),'median',round(float(np.median(al)),6) if al else None,'joint',sum(r['common']>0 and r['private']>0 for r in z),flush=True)
    (ar.OUT/'budget.json').write_text(json.dumps(logs))
if __name__=='__main__':
    with threadpool_limits(1):main()
