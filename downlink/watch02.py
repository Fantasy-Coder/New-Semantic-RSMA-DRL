"""Restore missing Common comparator for fixed draws 201-203."""
from .watch01 import *
def main():
    model,gs=a.data()
    assert len(gs)==105 and not set(TRAIN)&{g[0]['sc'] for g in gs}
    old=read(p.OUT/'repeat.json')
    prev={(d,s,f,k):v for d,s,f,k,*v in old}
    assert len(prev)==len(old)==2835
    res={}
    for d in (201,202,203):
        name=f'common{d}.json'
        if not (OUT/name).exists():
            save(name,[r for g in gs for r in ev.evaluate(g,list(draws(g,d)),'Common',model,None,g[0])])
    for k in ('bc','pair'):
        delta=[]
        for d in (201,202,203):
            z=read(OUT/f'common{d}.json')
            assert len(sig(z))==525
            delta.append([[np.mean([prev[d,s,r['fr'],k+str(i)][0]-100*r['driving'] for r in z if r['sc']==s]) for s in sorted({r['sc'] for r in z})] for i in range(3)])
        res[k]=interval(np.mean(delta,0))
        res[k]['draws']=np.mean(delta,(1,2)).tolist()
    print(res)
    if not (OUT/'replica_common.json').exists():save('replica_common.json',res)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):main()
