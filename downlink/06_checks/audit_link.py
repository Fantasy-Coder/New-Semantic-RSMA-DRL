"""Sensitivity checks on the existing 105 train snapshots, err=.02."""
import json
import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits
from .audit_radio import demand,plan,rates,channel,phy,OUT,N
from .joint_screen import ROOT,sensor_pose
def db(x):return 10*np.log10(x)
def quant(x):return np.percentile(x,[10,50,90]).round(4)
def main():
    frames={(r['scene_index'],r['frame']):r for r in map(json.loads,(ROOT/'frames.jsonl').open()) if r['split']=='train'}
    groups=demand()
    old={(r['sc'],r['t']):r for r in map(json.loads,(OUT/'packets.jsonl').read_text().splitlines()) if r['slot']==0 and r['tag']=='RSMA' and r['e']==.02}
    dist=[]; power=[]; pr=[]; sinr=[]; ratios=[]; logs=[]
    for g in groups:
        sc,fr=g[0]['sc'],g[0]['fr']
        sensors=frames[sc,fr]['sensors']
        for s in g:
            assert np.allclose(s['xy'],sensor_pose(sensors[s['car']])[:2,3]-sensor_pose(sensors['0'])[:2,3])
            dist.append(np.linalg.norm(s['xy']))
        H,G=next(channel(g,.02,np.random.default_rng([84,sc,fr])))
        power.extend(phy.PT*np.linalg.norm(G,axis=1)**2)
        for floor,res in [(0,0),(.01,0),(0,1e-5),(0,1e-4),(0,1e-3)]:
            p,v,c,W=plan(g,H,.02,[73,sc,fr],refine=True,floor=floor,residual=res)
            i=v.argmax(); j=np.where((p[:,0]==0)|(p[:,0]==1),v,-np.inf).argmax()
            a=rates(G[None],W,res)[0]
            ok=a[:,:,0]>=c[:,:,0]
            x=c[:,0,0]*ok.all(1)
            y=(c[:,:,1]*ok*(a[:,:,1]>=c[:,:,1])).sum(1)
            good=x+y
            alpha=p[i,0]
            assert alpha==1 or 1-alpha>=floor-1e-10
            if not floor and not res:
                assert np.isclose(good[i],old[sc,fr]['independent'])
                base=good[j]
                if 0<alpha<1:
                    rx=abs(G@W[i])**2
                    sig=rx[:,1:].diagonal(); ids=sig>0
                    pr.extend(db(sig[ids]/N))
                    sinr.extend(db(sig[ids]/(N+np.maximum(0,rx[:,1:].sum(1)-sig)[ids])))
                    ratios.extend(db(rx[ids,0]/sig[ids]))
            assert np.isclose(base,good[j])
            logs.append(dict(scene=sc,frame=fr,floor=floor,res=res,alpha=alpha,common=x[i],private=y[i],switch=base))
    assert len(groups)==105 and len(dist)==350
    print('noise dBm',db(N)+30,'horizontal m',quant(dist),'MRT rx dBm',quant(db(power)+30),'MRT SNR',quant(db(np.array(power)/N)))
    print('mixed active private streams',len(pr),'SNR',quant(pr),'SINR',quant(sinr),'received C/P dB',quant(ratios))
    for floor,res in dict.fromkeys((r['floor'],r['res']) for r in logs):
        z=[r for r in logs if r['floor']==floor and r['res']==res]
        a,b,c=np.array([[r['common'],r['private'],r['switch']] for r in z]).T
        d=(a+b-c).reshape(21,5).mean(1)
        h=t.ppf(.975,20)*d.std(ddof=1)/np.sqrt(21)
        print(floor,res,'mix',sum(0<r['alpha']<1 for r in z),'C P total Switch delta% CI bits',np.round([a.mean(),b.mean(),(a+b).mean(),c.mean(),100*((a+b).mean()/c.mean()-1),d.mean()-h,d.mean()+h],3))
    (OUT/'link.json').write_text(json.dumps(logs))
if __name__=='__main__':
    with threadpool_limits(1):main()
