from .watch21 import *
OUT=a.OUT/'watch25'
DS=(201,202,203)
hist={(d,s,f,k):v for d,s,f,k,*v in read(a.OUT/'paired_ppo/repeat.json')}
def check(z):
    r=z[0]
    assert len(z)==5 and [x['slot'] for x in z]==list(range(1,6))
    if r['tag'].startswith('bc'):
        v=hist[r['draw'],r['sc'],r['fr'],r['tag']]
        scores=[100*np.mean([x[k] for x in z if x[k]!=None]) for k in ('driving','iou','near')]
        assert np.allclose(scores,v[:3],rtol=0,atol=1e-10)
        assert [sum(x['mode']=='M' for x in z),sum(x['p'] for x in z),sum(x['c'] for x in z)]==v[3:]
    for x in z:assert (x['mode']=='M')==(min(x['stats'].get('sent_'+s,0) for s in 'cp')>0)
def run25(ids):
    model,gs=a.data()
    assert len(gs)==105 and len(dev)==21 and sorted({g[0]['sc'] for g in gs})==dev and not set(dev)&set(TRAIN)
    nets={'Common':None}
    for i,d in enumerate(dirs):
        nets[f'bc{i}']=policy('bc',i)
        n=Policy();n.load_state_dict(torch.load(d/f'pair{i}.pt',weights_only=True));nets[f'local{i}']=n.eval()
    for sc in ids:
        path=OUT/f'scene{sc}.json'
        if path.exists():continue
        rows=[];rng=np.random.default_rng(2500+sc)
        for g in gs:
            if g[0]['sc']!=sc:continue
            for d in DS:
                slots=list(draws(g,d))
                for k in rng.permutation(list(nets)):
                    z=ev.evaluate(g,slots,str(k),model,nets[k],g[0])
                    for r in z:r['draw']=d
                    check(z);rows.extend(z)
        assert len(rows)==525
        store(path,rows)
def measure(v):
    def both(r,k):return min(r['stats'].get(k+'_'+s,0) for s in 'cp')>0
    return dict(score=[100*np.mean([r[k] for r in v if r[k]!=None]) for k in ('driving','iou','near')],n=len(v),active=sum(r['active'] for r in v),mixed=sum(both(r,'sent') for r in v),rx=sum(both(r,'rx') for r in v),fallback=sum(r['fallback'] for r in v),private=100*sum(r['p'] for r in v)/sum(r['p']+r['c'] for r in v),ms=np.percentile([r['ms'] for r in v if r['active']],[50,95]).tolist())
def summary(ids):
    rows=sum([read(OUT/f'scene{s}.json') for s in ids],[])
    for j in range(0,len(rows),5):check(rows[j:j+5])
    assert len({(r['sc'],r['fr'],r['slot'],r['draw'],r['tag']) for r in rows})==len(rows)==525*len(ids)
    res=dict(ids=ids,cells=[],total={})
    for k in ('Common','bc','local'):
        res['total'][k]=measure([r for r in rows if r['tag'].startswith(k)])
    delta=[]
    for i in range(3):
        for d in DS:
            arms=[[r for r in rows if r['tag']==k and r['draw']==d] for k in ('Common',f'bc{i}',f'local{i}')]
            c,b,l=map(measure,arms)
            res['cells'].append(dict(seed=i,draw=d,bc=b,local=l,common=c,passed=bool(l['score'][0]>=c['score'][0] and l['mixed']>=.1*l['n'] and 10<=l['private']<=90)))
            delta.append([[100*np.mean([r['driving'] for r in v if r['sc']==sc]) for v in arms] for sc in ids])
    x=np.array(delta).reshape(3,3,len(ids),3)
    for k,j in [('bc',1),('Common',0)]:
        y=x[:,:,:,2]-x[:,:,:,j];v=y.mean((0,1));m=v.mean()
        out=dict(mean=m,seed=y.mean((1,2)).tolist(),grid=y.mean(2).tolist(),scene=v.tolist(),wins=int(sum(v>1e-10)))
        if len(ids)>1:
            h=student.ppf(.975,len(ids)-1)*v.std(ddof=1)/np.sqrt(len(ids));out['ci']=[m-h,m+h]
        res['vs'+k]=out
    print(res['total'],res['vsbc'],res['vsCommon']['mean'])
    print([(v['seed'],v['draw'],round(v['local']['private'],2),v['passed']) for v in res['cells']])
    p=OUT/('pilot.json' if len(ids)==1 else 'summary.json')
    if p.exists():assert read(p)==res
    else:store(p,res)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True);ids=dev[:1] if '--pilot' in sys.argv else dev
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):
        if '--report' not in sys.argv:run25(ids)
        summary(ids)
