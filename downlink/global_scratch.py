"""Only change watch12 initialization. No teacher or teacher checkpoint."""
from . import watch12 as tr
from .watch12 import *
from .watch04 import store
D=a.OUT/'global_review'
def scratch(tag,i):
    assert i==0
    torch.manual_seed(i)
    return w.Policy()
def main():
    D.mkdir(exist_ok=True)
    path=D/'pair0.pt'
    if not path.exists():
        with patch.object(tr,'OUT',D),patch.object(tr,'load',scratch):
            tr.train(b.groups(),0)
    assert len(w.read(D/'train0.json'))==24
    net=w.Policy();net.load_state_dict(torch.load(path,weights_only=True))
    agents={'Common':None,'initial':scratch(None,0).eval(),'scratch':net.eval()}
    model,gs=a.data()
    assert len(gs)==105 and not set(w.TRAIN)&{g[0]['sc'] for g in gs}
    cases=[(g,a.slots(g)) for g in gs]
    for size in set(map(len,gs)):
        g,d=next(r for r in cases if len(r[0])==size)
        for k,n in agents.items():ev.evaluate(g,d,k,model,n,g[0])
    rng=np.random.default_rng(236);rounds=[]
    for rep in range(3):
        dest=D/f'round{rep}.json';rows={k:[] for k in agents}
        for i in rng.permutation(len(gs)):
            g,d=cases[i]
            for k in rng.permutation(list(agents)):
                if not dest.exists():rows[k].extend(ev.evaluate(g,d,k,model,agents[k],g[0]))
        if not dest.exists():store(dest,rows)
        rounds.append(w.read(dest))
    assert w.sig(rounds[0]['Common'])==w.sig(w.read(a.OUT/'watch12/round0.json')['Common'])
    res={}
    for k,v in rounds[0].items():
        assert len(w.sig(v))==525 and all(w.sig(v)==w.sig(z[k]) for z in rounds)
        def both(r,t):return min(r['stats'].get(t+'_'+s,0) for s in 'cp')>0
        assert all((r['mode']=='M')==both(r,'sent') for r in v)
        res[k]=dict(metrics=w.metrics(sum([z[k] for z in rounds],[])),modes=[sum(r['mode']==m for r in v) for m in ['C','P','M','idle']],rx=sum(both(r,'rx') for r in v),back=sum(r['fallback'] for r in v),active=sum(r['active'] for r in v))
    print(res)
    if not (D/'summary.json').exists():store(D/'summary.json',res)
    else:assert w.read(D/'summary.json')==res
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):main()
