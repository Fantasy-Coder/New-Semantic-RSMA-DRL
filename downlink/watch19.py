from .watch17 import *
OUT=a.OUT/'watch19'
def negatives():
    p=a.OUT/'watch18';v=read(p/'summary.json');out={}
    for sc,d in zip(v['ids'],v['delta']):
        if d>=-1e-10:continue
        r=read(p/f'scene{sc}.json')
        z={str(f):sum((1-2*x['off'])*x['driving'] for x in r if x['fr']==f)*100/15 for f in sorted({x['fr'] for x in r})}
        assert abs(sum(z.values())/5-d)<1e-10
        out[str(sc)]=z
    return out
def run(ids,mask=False):
    model,_=cache('train')
    with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and set(TRAIN)=={g[0]['sc'] for g in gs}
    nets=[]
    for i in range(3):
        d=a.OUT/'watch13'/str(i) if i else a.OUT/'watch12'
        net=Policy();net.load_state_dict(torch.load(d/f'pair{i}.pt',weights_only=True));nets.append(net.eval())
    for sc in ids:
        path=OUT/f'{int(mask)}scene{sc}.json'
        if path.exists():continue
        prev=read(R/path.name[1:]);rows=[]
        for g in gs:
            if g[0]['sc']!=sc:continue
            slots=list(draws(g,102))
            for i,net in enumerate(nets):
                logits=[]
                def hook(mod,args,y):
                    logits.append(y[0].tolist())
                    if mask:
                        y=y.clone();y[:,2]=-torch.inf
                    return y
                def agent(x,greedy):
                    j,z,_,_=net(x,greedy=greedy)
                    if j.item()>31:
                        assert not mask
                        j=torch.zeros_like(j)
                    return j,z,None,None
                with net.mode.register_forward_hook(hook):
                    v=ev.evaluate(g,slots,'probe',model,agent,g[0])
                it=iter(logits)
                for r in v:
                    q=next(it) if r['active'] else None
                    r.update(seed=i,logits=q)
                    assert r['mode']!='M'
                    if not mask:
                        b=next(x for x in prev if x['off'] and x['seed']==i and x['fr']==r['fr'] and x['slot']==r['slot'])
                        assert all(r[k]==b[k] for k in r if k not in ('ms','front','logits'))
                        assert (b['req']>31)==bool(q and np.argmax(q)==2)
                rows.extend(v)
        assert len(rows)==75
        store(path,rows)
def main(ids):
    if '--report' not in sys.argv:run(ids)
    def loadrows(k):return sum([read(OUT/f'{k}scene{s}.json') for s in ids],[])
    v=loadrows(0)
    m=[r for r in v if r['logits'] and np.argmax(r['logits'])==2]
    p=[r for r in m if r['logits'][1]>r['logits'][0]]
    res=dict(n=len(m),private=len(p),negatives=negatives(),by_scene=[[s,sum(r['sc']==s for r in m),sum(r['sc']==s for r in p)] for s in ids])
    if p:
        if '--report' not in sys.argv:run(ids,True)
        y=loadrows(1)
        assert [(r['sc'],r['fr'],r['seed'],r['slot']) for r in v]==[(r['sc'],r['fr'],r['seed'],r['slot']) for r in y]
        diff=np.array([100*(b['driving']-a0['driving']) for a0,b in zip(v,y)])
        for k,vals in [('sc',ids),('seed',range(3))]:
            res[k]=[float(diff[[r[k]==s for r in v]].mean()) for s in vals]
        for r in v+y:r['req']=32 if r['logits'] and np.argmax(r['logits'])==2 else -1
        res['metrics']=[metrics(z) for z in (v,y)]
    print({k:b for k,b in res.items() if k!='negatives'})
    dest=OUT/('pilot.json' if len(ids)==1 else 'summary.json')
    if dest.exists():assert read(dest)==res
    else:store(dest,res)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):
        main(TRAIN[:1] if '--pilot' in sys.argv else TRAIN)

