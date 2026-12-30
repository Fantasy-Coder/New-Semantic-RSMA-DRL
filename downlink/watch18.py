from .watch10 import *
from scipy.stats import t as student
R=a.OUT/'watch18'
def run18(ids):
    model,gs=a.data()
    assert len(gs)==105 and sorted({g[0]['sc'] for g in gs})==dev and not set(dev)&set(TRAIN)
    nets=[]
    for i in range(3):
        d=a.OUT/'watch13'/str(i) if i else a.OUT/'watch12'
        net=Policy();net.load_state_dict(torch.load(d/f'pair{i}.pt',weights_only=True));nets.append(net.eval())
    for sc in ids:
        path=R/f'scene{sc}.json'
        if path.exists():continue
        rows=[]
        for g in gs:
            if g[0]['sc']!=sc:continue
            slots=a.slots(g)
            for i,net in enumerate(nets):
                pair={}
                for off in ([0,1] if (i+len(rows)//6)%2==0 else [1,0]):
                    requests=[]
                    def agent(x,greedy):
                        j,z,_,_=net(x,greedy=greedy)
                        requests.append(j.item())
                        if off and j.item()>31:j=torch.zeros_like(j)
                        return j,z,None,None
                    v=ev.evaluate(g,slots,'probe',model,agent,g[0])
                    it=iter(requests)
                    for r in v:
                        r.update(seed=i,off=off,req=next(it) if r['active'] else -1)
                        q=r['stats']
                        assert (r['mode']=='M')==(min(q.get('sent_c',0),q.get('sent_p',0))>0)
                        assert not off or r['mode']!='M'
                    pair[off]=v
                diverged=False
                for b,c in zip(pair[0],pair[1]):
                    if not diverged:
                        assert b['req']==c['req']
                        diverged=b['req']>31
                        if not diverged:assert b['stats']==c['stats'] and b['driving']==c['driving']
                rows.extend(pair[0]+pair[1])
        assert len(rows)==150
        store(path,rows)
def metrics(v):
    def both(r,k):return min(r['stats'].get(k+'_'+s,0) for s in 'cp')>0
    return dict(score=[100*np.mean([r[k] for r in v if r[k]!=None]) for k in ('driving','iou','near')],
        n=len(v),active=sum(r['active'] for r in v),requests=sum(r['req']>31 for r in v),
        mixed=sum(both(r,'sent') for r in v),rx=sum(both(r,'rx') for r in v),
        fallback=sum(r['fallback'] for r in v),private=100*sum(r['p'] for r in v)/sum(r['p']+r['c'] for r in v),
        ms=np.percentile([r['ms'] for r in v if r['active']],[50,95]).tolist())
def report(ids):
    rows=sum([read(R/f'scene{s}.json') for s in ids],[])
    for r in rows:
        if not r['off']:
            ref=refs[r['seed']][r['sc'],r['fr'],r['slot']]
            assert all(r[k]==ref[k] for k in ref if k not in ('tag','ms','front'))
    def arms(v):return [metrics([r for r in v if r['off']==o]) for o in (0,1)]
    seeds=[arms([r for r in rows if r['seed']==i]) for i in range(3)]
    scene=[arms([r for r in rows if r['sc']==s]) for s in ids]
    diff=np.array([u['score'][0]-v['score'][0] for u,v in scene])
    res=dict(total=arms(rows),seeds=seeds,scene=scene,delta=diff.tolist())
    if len(ids)>1:
        h=student.ppf(.975,len(ids)-1)*diff.std(ddof=1)/np.sqrt(len(ids))
        res['ci']=[diff.mean()-h,diff.mean()+h]
    res['ids']=ids
    if len(ids)>1:
        def diag(x):
            h=student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
            return dict(mean=x.mean(),ci=[x.mean()-h,x.mean()+h],wins=int(sum(x>1e-10)),loss=int(sum(x< -1e-10)),top=ids[x.argmax()],share=x.max()/x[x>0].sum() if x.max()>0 else None,rest=np.delete(x,x.argmax()).mean(),diff=x.tolist())
        res['diag']=[diag(diff)]
        for i in range(3):
            x=[arms([r for r in rows if r['sc']==s and r['seed']==i]) for s in ids]
            res['diag'].append(diag(np.array([u['score'][0]-v['score'][0] for u,v in x])))
    print(res['total'],res['delta'],res.get('ci'))
    p=R/('pilot.json' if len(ids)==1 else 'summary.json')
    if p.exists():assert read(p)==res
    else:store(p,res)
if __name__=='__main__':
    refs=[{(r['sc'],r['fr'],r['slot']):r for r in read(d/'round0.json')[f'local{i}']} for i,d in enumerate([a.OUT/'watch12',a.OUT/'watch13/1',a.OUT/'watch13/2'])]
    dev=sorted({k[0] for k in refs[0]})
    assert len(dev)==21 and all(r.keys()==refs[0].keys() for r in refs)
    R.mkdir(exist_ok=True);ids=dev[:1] if '--pilot' in sys.argv else dev
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):
        if '--report' not in sys.argv:run18(ids)
        report(ids)

