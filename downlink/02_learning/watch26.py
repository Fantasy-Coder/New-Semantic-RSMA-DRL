from .watch12 import *
from . import watch12 as tr
from .watch04 import store,P
import hashlib
D=a.OUT/'watch26'
OLD=a.OUT/'watch03'
def run(i):
    d=D/str(i);d.mkdir(parents=True,exist_ok=True)
    assert (OLD/'demo.pt').read_bytes()==(b.OUT/'demo.pt').read_bytes()
    path=OLD/f'bc{i}.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==P['weights'][str(path.relative_to(a.OUT))]
    with patch.object(b,'OUT',OLD):
        net=load('bc',i)
        with patch.object(tr,'OUT',d):
            if not (d/f'pair{i}.pt').exists():tr.train(b.groups(),i)
    assert len(w.read(d/f'train{i}.json'))==24
    new=w.Policy();new.load_state_dict(torch.load(d/f'pair{i}.pt',weights_only=True))
    agents={f'bc{i}':net,f'local{i}':new.eval()}
    model,gs=a.data()
    assert len(gs)==105 and not set(w.TRAIN)&{g[0]['sc'] for g in gs}
    cases=[(g,a.slots(g)) for g in gs]
    for n in sorted(set(map(len,gs))):
        g,slots=next(x for x in cases if len(x[0])==n)
        for k,v in agents.items():ev.evaluate(g,slots,k,model,v,g[0])
    rng=np.random.default_rng(236)
    for rep in range(3):
        dest=d/f'round{rep}.json'
        rows={k:[] for k in agents}
        for ix in rng.permutation(len(gs)):
            g,slots=cases[ix]
            for k in rng.permutation(list(agents)):
                if not dest.exists():rows[k].extend(ev.evaluate(g,slots,k,model,agents[k],g[0]))
        if not dest.exists():
            old=w.read(OLD/dest.name)
            assert w.sig(rows[f'bc{i}'])==w.sig(old[f'bc{i}'])
            assert w.sig(old['Common'])==w.sig(w.read(w.OUT/dest.name)['Common'])
            for k in ['Common',f'pair{i}']:rows[k]=old[k]
            rows['RSMA']=w.read(w.OUT/dest.name)['RSMA']
            if rep:assert w.sig(rows[f'local{i}'])==w.sig(w.read(d/'round0.json')[f'local{i}'])
            store(dest,rows)
            print(i,rep,w.metrics(rows[f'local{i}']),flush=True)
    rounds=[w.read(d/f'round{j}.json') for j in range(3)]
    result={k:w.metrics(sum([v[k] for v in rounds],[])) for k in rounds[0]}
    if not (d/'summary.json').exists():store(d/'summary.json',result)
    else:assert w.read(d/'summary.json')==result
    print(i,result,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):
        for i in ([3] if '--pilot' in sys.argv else [3,4,5]):
            if not (D/str(i)/'summary.json').exists():run(i)
