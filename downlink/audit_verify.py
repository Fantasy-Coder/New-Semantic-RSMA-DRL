"""Reconstruct round-two first-slot decisions to verify actual private service."""
from .audit_radio import *
def verify():
    rows=list(map(json.loads,(OUT/'packets.jsonl').read_text().splitlines()))
    groups=demand()
    for e in [0,.02,.1]:
        records=[r for r in rows if r['slot']==0 and r['tag']=='RSMA' and r['e']==e]
        vals=[]
        for r,g in zip(records,groups,strict=True):
            sc,t=g[0]['sc'],g[0]['fr']
            assert (sc,t)==(r['sc'],r['t'])
            H,G=next(channel(g,e,np.random.default_rng([84,sc,t])))
            p,v,c,W=plan(g,H,e,[73,sc,t],refine=True)
            i=v.argmax()
            a=rates(G[None],W[i:i+1])[0,0]
            ok=a[:,0]>=c[i,:,0]
            x=c[i,0,0]*ok.all()
            y=c[i,:,1]*ok*(a[:,1]>=c[i,:,1])
            assert np.isclose(x+y.sum(),r['independent'])
            vals.append([p[i,0],x,y.sum(),(y>0).sum(),x>0 and y.sum()>0])
        z=np.array(vals); mixed=z[(z[:,0]>0)&(z[:,0]<1)]
        sw=np.array([r['independent'] for r in rows if r['slot']==0 and r['tag']=='Switch' and r['e']==e])
        diff=(z[:,1]+z[:,2]-sw).reshape(-1,5).mean(1)
        from scipy.stats import t as student
        d=student.ppf(.975,20)*diff.std(ddof=1)/np.sqrt(len(diff))
        print(e,'mean common/private, active private users, joint success',z.mean(0),'mixed median alpha',np.median(mixed[:,0]),'paired diff, CI',diff.mean(),diff.mean()-d,diff.mean()+d)
if __name__=='__main__':
    with threadpool_limits(1):verify()
