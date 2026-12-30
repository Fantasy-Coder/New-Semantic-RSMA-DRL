"""Development only. Run after ppo_scale1 0,1,2."""
from . import dev6 as d
from .sac_aligned_eval import summarize
from .ppo_scale1 import OUT
import numpy as np

def main():
    model,gs=d.dev()
    old=d.read(d.D/'rows.json')
    jobs=[]
    runs=['BC','1x','4x','10x']
    rows={k:[] for k in runs}
    hashes={}
    for kind,i,p in d.paths():
        if i>=3 or kind!='bc':continue
        for name,ep in zip(runs,[0,24,96,240]):
            path=OUT/f'{i}_{ep}.pt' if ep else p
            hashes[path.name]=d.digest(path)
            jobs.append((name,kind,d.network(path),i,5,1))
    rng=np.random.default_rng(123)
    warm=set()
    for ix in rng.permutation(len(gs)):
        g=gs[ix];slots=d.a.slots(g)
        if len(g) not in warm:
            for job in jobs:d.episode(g,slots,model,*job[1:])
            warm.add(len(g))
        for j in rng.permutation(len(jobs)):
            name,*args=jobs[j]
            rows[name].extend(d.episode(g,slots,model,*args))
    def arr(r):return np.array(sorted(r,key=lambda x:x[:5]))
    for k,base in [('BC','bc_K5r'),('1x','pair_v2_K5r')]:
        prior=[r for r in old[base] if r[2]<3]
        np.testing.assert_allclose(np.delete(arr(rows[k]),8,1),np.delete(arr(prior),8,1),atol=1e-10,rtol=0)
    results={}
    for k,r in rows.items():
        assert len(r)==1575
        results[k]=dict(total=summarize(r),seeds=[summarize([x for x in r if x[2]==i]) for i in range(3)])
        print(k,results[k]['total'],flush=True)
    for k in ['Common','RSMA','heur95_K5r']:
        results[k]=summarize(old[k])
    def scene(r):
        return np.array([np.mean([x[5:8] for x in r if x[0]==s],0) for s in sorted({x[0] for x in r})])
    comparisons={}
    for x,y in [('10x','1x'),('4x','1x'),('1x','BC'),('4x','BC'),('10x','BC'),('10x','4x')]:
        z=scene(rows[x])-scene(rows[y])
        m=z.mean(0);h=d.student.ppf(.975,20)*z.std(0,ddof=1)/np.sqrt(21)
        comparisons[x+'-'+y]=dict(delta=m.tolist(),low=(m-h).tolist(),high=(m+h).tolist(),wins=int(sum(z[:,0]>1e-9)),losses=int(sum(z[:,0]<-1e-9)),by_scene=z.tolist())
        print(x,y,m[0],m[0]-h[0],m[0]+h[0])
    d.save(OUT/'rows.json',rows)
    d.save(OUT/'summary.json',dict(results=results,comparisons=comparisons,weights=hashes))

if __name__=='__main__':
    l,n,p=d.single()
    with l,n,p:main()
