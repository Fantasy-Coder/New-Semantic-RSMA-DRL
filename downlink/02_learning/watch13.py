from .watch12 import *
from . import watch12 as train12
ROOT13=a.OUT/'watch13'
def main(seed):
    OUT=ROOT13/str(seed)
    OUT.mkdir(exist_ok=True,parents=True)
    with patch.object(train12,'OUT',OUT):
        if not (OUT/f'pair{seed}.pt').exists():train12.train(b.groups(),seed)
        assert len(w.read(OUT/f'train{seed}.json'))==24
    new=f'local{seed}'
    model,gs=a.data()
    assert len(gs)==105 and not set(w.TRAIN)&{g[0]['sc'] for g in gs}
    net=w.Policy()
    net.load_state_dict(torch.load(OUT/f'pair{seed}.pt',weights_only=True))
    agents={'Common':None,'RSMA':None,f'bc{seed}':w.load('bc',seed),f'pair{seed}':w.load('pair',seed),new:net.eval()}
    cases=[(g,a.slots(g)) for g in gs]
    old=w.read(w.OUT/'round0.json')
    rng=np.random.default_rng(236)
    with patch.multiple(ev,observe=observe,LEGACY=False),patch.object(w,'OUT',OUT):
        for n in sorted(set(map(len,gs))):
            g,d=next(x for x in cases if len(x[0])==n)
            for k,v in agents.items():ev.evaluate(g,d,k,model,v,g[0])
        rounds=[]
        for rep in range(3):
            name=f'round{rep}.json'
            rows={k:[] for k in agents}
            for ix in rng.permutation(len(gs)):
                g,d=cases[ix]
                for k in rng.permutation(list(agents)):
                    if not (OUT/name).exists():rows[k].extend(ev.evaluate(g,d,k,model,agents[k],g[0]))
            if not (OUT/name).exists():w.save(name,rows)
            rows=w.read(OUT/name)
            for k,v in rows.items():
                assert len(w.sig(v))==525
                if k in old:assert w.sig(v)==w.sig(old[k]),k
                if rep:assert w.sig(v)==w.sig(rounds[0][k])
            rounds.append(rows);print(name,flush=True)
        res={};scores={}
        for k,v in rounds[0].items():
            res[k]=w.metrics(sum([r[k] for r in rounds],[]))
            scores[k]=np.array([100*np.mean([r['driving'] for r in v if r['sc']==s]) for s in sorted({r['sc'] for r in v})])
            print(k,np.round(res[k],5),sum(r['fallback'] for r in v),sum(r['active'] for r in v))
        for k in agents:
            if k!=new:
                res['vs'+k]=w.interval((scores[new]-scores[k])[None])
                print(k,res['vs'+k])
        if not (OUT/'summary.json').exists():w.save('summary.json',res)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        for seed in (1,2):main(seed)

