"""Three additional seeds without new teacher or model selection."""
from .watch01 import *
from . import paired_ppo as p,bc_hppo as b
DIR=a.OUT/'watch03'
def main():
    DIR.mkdir(exist_ok=True)
    demo=b.OUT/'demo.pt'
    gs=b.groups()
    with patch.object(b,'OUT',DIR),patch.object(p,'OUT',DIR):
        import shutil
        if not (DIR/'demo.pt').exists():shutil.copyfile(demo,DIR/'demo.pt')
        assert demo.read_bytes()==(DIR/'demo.pt').read_bytes()
        for i in (3,4,5):
            if not (DIR/f'bc{i}.pt').exists():
                torch.manual_seed(i);b.clone(Policy(),i)
            if not (DIR/f'pair{i}.pt').exists():p.train(gs,i)
        agents={k+str(i):load(k,i) for i in (3,4,5) for k in ('bc','pair')}
    agents['Common']=None
    model,gs=a.data()
    assert len(gs)==105 and not set(TRAIN)&{g[0]['sc'] for g in gs}
    cases=[(g,a.slots(g)) for g in gs]
    for n in sorted(set(map(len,gs))):
        g,d=next(x for x in cases if len(x[0])==n)
        for k,v in agents.items():ev.evaluate(g,d,k,model,v,g[0])
    rng=np.random.default_rng(236);rounds=[]
    for rep in range(3):
        dest=DIR/f'round{rep}.json'
        rows={k:[] for k in agents}
        for ix in rng.permutation(len(gs)):
            g,d=cases[ix]
            for k in rng.permutation(list(agents)):
                if not dest.exists():rows[k].extend(ev.evaluate(g,d,k,model,agents[k],g[0]))
        if not dest.exists():
            with patch('downlink.watch01.OUT',DIR):save(dest.name,rows)
        rounds.append(read(dest));print(dest.name,flush=True)
    res={};scores={}
    for k,z in rounds[0].items():
        assert len(sig(z))==525 and all(sig(z)==sig(r[k]) for r in rounds)
        res[k]=metrics(sum([r[k] for r in rounds],[]))
        scores[k]=np.array([100*np.mean([r['driving'] for r in z if r['sc']==s]) for s in sorted({r['sc'] for r in z})])
        print(k,np.round(res[k],5))
    assert sig(rounds[0]['Common'])==sig(read(OUT/'round0.json')['Common'])
    for k in ('bc','Common'):
        res['vs_'+k]=interval(np.stack([scores[f'pair{i}']-scores['Common' if k=='Common' else f'bc{i}'] for i in (3,4,5)]))
        print(k,res['vs_'+k])
    if not (DIR/'summary.json').exists():
        with patch('downlink.watch01.OUT',DIR):save('summary.json',res)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):main()
