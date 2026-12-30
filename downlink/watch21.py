from .watch17 import *
from .watch01 import load as policy
OUT=a.OUT/'watch21'
dirs=[a.OUT/'watch12',a.OUT/'watch13/1',a.OUT/'watch13/2']
refs=[{(r['sc'],r['fr'],r['slot']):r for r in read(d/'round0.json')[f'bc{i}']} for i,d in enumerate(dirs)]
dev=sorted({k[0] for k in refs[0]})
def run(ids):
    model,gs=a.data()
    assert len(gs)==105 and len(dev)==21 and sorted({g[0]['sc'] for g in gs})==dev and not set(dev)&set(TRAIN)
    nets=[policy('bc',i) for i in range(3)]
    for sc in ids:
        path=OUT/f'scene{sc}.json'
        if path.exists():continue
        rows=[]
        for g in gs:
            if g[0]['sc']!=sc:continue
            slots=a.slots(g)
            for i,net in enumerate(nets):
                arms={}
                for off in ([0,1] if (len(rows)//10)%2==0 else [1,0]):
                    logits=[]
                    def hook(mod,args,y):
                        logits.append(y[0].tolist())
                        if off:
                            y=y.clone();y[:,2]=-torch.inf
                        return y
                    with net.mode.register_forward_hook(hook):
                        v=ev.evaluate(g,slots,'probe',model,net,g[0])
                    it=iter(logits)
                    for r in v:
                        q=next(it) if r['active'] else None
                        r.update(seed=i,off=off,logits=q,req=int(np.argmax(q)) if q else -1)
                        assert (r['mode']=='M')==(min(r['stats'].get('sent_'+k,0) for k in 'cp')>0)
                        assert not off or r['mode']!='M'
                    arms[off]=v;rows.extend(v)
                for u,v in zip(arms[0],arms[1]):
                    assert u['logits']==v['logits']
                    if u['req']==2:break
                    assert u['stats']==v['stats'] and u['driving']==v['driving']
        assert len(rows)==150
        check(rows);store(path,rows)
def check(rows):
    for r in rows:
        if not r['off']:
            b=refs[r['seed']][r['sc'],r['fr'],r['slot']]
            assert all(r[k]==b[k] for k in b if k not in ('ms','front','tag'))
def report(ids):
    sets=[];totals=[];seedstats=[]
    for d in (OUT,a.OUT/'watch20'):
        rows=sum([read(d/f'scene{s}.json') for s in ids],[])
        if d==OUT:check(rows)
        dic={(r['sc'],r['seed'],r['off'],r['fr'],r['slot']):r for r in rows}
        assert len(dic)==150*len(ids)
        if sets:assert keys==sorted(dic)
        keys=sorted(dic)
        sets.append(np.array([100*dic[k]['driving'] for k in keys]).reshape(len(ids),3,2,25).mean(-1))
        def arm(v):
            m=metrics(v)
            if d==OUT:m['requests']=sum(r['req']==2 for r in v)
            return m
        totals.append([arm([r for r in rows if r['off']==o]) for o in (0,1)])
        seedstats.append([[arm([r for r in rows if r['off']==o and r['seed']==i]) for o in (0,1)] for i in range(3)])
    bc,ft=sets
    def stats(x):
        y=x.mean(1);m=y.mean();s=dict(mean=m,seeds=x.mean(0).tolist(),scene=y.tolist(),wins=int(sum(y>1e-10)),loss=int(sum(y< -1e-10)))
        if len(ids)>1:
            h=student.ppf(.975,len(ids)-1)*y.std(ddof=1)/np.sqrt(len(ids));s['ci']=[m-h,m+h]
        return s
    b,p=[v[:,:,0]-v[:,:,1] for v in sets]
    res=dict(ids=ids,totals=totals,seedstats=seedstats,bc=stats(b),ppo=stats(p),native=stats((ft-bc)[:,:,0]),masked=stats((ft-bc)[:,:,1]),interaction=stats(p-b))
    print(totals[0])
    for k in ('bc','ppo','native','masked','interaction'):print(k,{l:v for l,v in res[k].items() if l!='scene'})
    path=OUT/('pilot.json' if len(ids)==1 else 'summary.json')
    if path.exists():assert read(path)==res
    else:store(path,res)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True);ids=dev[:1] if '--pilot' in sys.argv else dev
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):
        if '--report' not in sys.argv:run(ids)
        report(ids)
