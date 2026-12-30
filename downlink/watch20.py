from .watch17 import *
from . import watch18 as prev
OUT=a.OUT/'watch20'
def run(ids):
    model,gs=a.data()
    assert len(gs)==105 and sorted({g[0]['sc'] for g in gs})==dev and not set(dev)&set(TRAIN)
    nets=[]
    for i,d in enumerate(dirs):
        net=Policy();net.load_state_dict(torch.load(d/f'pair{i}.pt',weights_only=True));nets.append(net.eval())
    for sc in ids:
        dest=OUT/f'scene{sc}.json'
        if dest.exists():continue
        old=read(prev.R/dest.name)
        records=[r for r in old if not r['off']]
        for g in gs:
            if g[0]['sc']!=sc:continue
            slots=a.slots(g)
            for i,net in enumerate(nets):
                logits=[]
                def hook(mod,args,y):
                    logits.append(y[0].tolist())
                    y=y.clone();y[:,2]=-torch.inf
                    return y
                with net.mode.register_forward_hook(hook):
                    v=ev.evaluate(g,slots,'probe',model,net,g[0])
                it=iter(logits);same=True
                for r in v:
                    q=next(it) if r['active'] else None
                    r.update(seed=i,off=1,logits=q,req=-1)
                    if q is not None:r['req']=int(np.argmax(q))
                    assert r['mode']!='M' and not min(r['stats'].get('sent_'+k,0) for k in 'cp')
                    if same:
                        b=next(x for x in old if x['off'] and x['seed']==i and x['fr']==r['fr'] and x['slot']==r['slot'])
                        assert (b['req']>31)==(r['req']==2)
                        same=not (r['req']==2 and q[1]>q[0])
                        if same:assert all(r[k]==b[k] for k in ('mode','fallback','driving','iou','near','stats'))
                records.extend(v)
        assert len(records)==150
        store(dest,records)
if __name__=='__main__':
    dirs=[a.OUT/'watch12',a.OUT/'watch13/1',a.OUT/'watch13/2']
    prev.refs=[{(r['sc'],r['fr'],r['slot']):r for r in read(d/'round0.json')[f'local{i}']} for i,d in enumerate(dirs)]
    dev=sorted({k[0] for k in prev.refs[0]})
    assert len(dev)==21
    OUT.mkdir(exist_ok=True);ids=dev[:1] if '--pilot' in sys.argv else dev
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):
        if '--report' not in sys.argv:run(ids)
        def measure(v):
            result=metrics(v)
            if v[0]['off']:result['requests']=sum(r['req']==2 for r in v)
            return result
        with patch.multiple(prev,R=OUT,metrics=measure):prev.report(ids)
