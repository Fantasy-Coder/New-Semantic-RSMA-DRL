"""Frozen algorithm holdout, not project-wide blind data. No model selection."""
from .watch01 import *
from .audit_motion import motion
from .joint_screen import load as snapshots
from .evaluate import codec
import hashlib
D=a.OUT/'watch04'
P=read(D/'plan.json')
def store(path,x):
    assert not path.exists()
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,default=lambda x:x.item(),allow_nan=False,indent=None))
    tmp.rename(path)
def run(D,ids):
    plan=P
    D.mkdir(exist_ok=True)
    if not (D/'plan.json').exists():store(D/'plan.json',dict(ids=ids,weights=P['weights']))
    if D.name!='watch04':assert read(D/'plan.json')==dict(ids=ids,weights=P['weights'])
    assert not plan['issues'] and not set(ids)&set(TRAIN)
    agents={'RSMA':None,'Common':None}
    for name,sha in plan['weights'].items():
        path=a.OUT/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        net=Policy();net.load_state_dict(torch.load(path,weights_only=True))
        agents[path.stem]=net.eval()
    assert len(agents)==14
    model,dev=a.data()
    assert not set(ids)&{g[0]['sc'] for g in dev}
    raw=snapshots([('train',i) for i in ids],codec)
    gs=[[s for s in raw if s['sc']==i and s['fr']==t] for i in ids for t in (10,30,50,70,90)]
    assert all(1<=len(g)<=5 for g in gs)
    meta=motion(gs)
    assert not any(k.startswith('fix/') for k in meta)
    for g in gs:
        for s in g:
            for k,o in s['o'].items():
                o['motion']=meta[f"{s['sc']}/{s['fr']}/{s['car']}/{k}"]
                if o['motion'][1] is None:o['motion'][1]=[0.,0.]
    cases=[(g,a.slots(g)) for g in gs]
    for n in sorted(set(map(len,gs))):
        g,d=next(x for x in cases if len(x[0])==n)
        for k,v in agents.items():ev.evaluate(g,d,k,model,v,g[0])
    rng=np.random.default_rng(236)
    for rep in range(3):
        dest=D/f'round{rep}.json'
        z={k:[] for k in agents}
        for ix in rng.permutation(len(gs)):
            g,d=cases[ix]
            for k in rng.permutation(list(agents)):
                if not dest.exists():z[k].extend(ev.evaluate(g,d,k,model,agents[k],g[0]))
        if not dest.exists():store(dest,z)
        print(dest.name,flush=True)
    report(D,ids)
def report(D,ids):
    n=len(ids)
    keys={(s,f,t) for s in ids for f in (10,30,50,70,90) for t in range(1,6)}
    rounds=[read(D/f'round{i}.json') for i in range(3)]
    res={};sc={}
    for k,z in rounds[0].items():
        assert len(z)==25*n and set(sig(z))==keys and all(sig(z)==sig(r[k]) for r in rounds)
        def score(rows):
            return [100*np.mean([r[m] for r in rows if r[m]!=None]) for m in ('driving','iou','near')]
        sc[k]=np.array([score([r for r in z if r['sc']==s]) for s in ids])
        def tot(m):return sum(r['stats'].get(m,0) for r in z)
        active=sum(r['active'] for r in z)
        both=sum(r['stats'].get('sent_c',0)>0 and r['stats'].get('sent_p',0)>0 for r in z)
        res[k]=score(z)+[sum(r['mode']=='M' for r in z),both,100*sum(r['fallback'] for r in z)/active,
          100*tot('eff_p')/(tot('eff_c')+tot('eff_p')),*np.percentile([r['ms'] for rr in rounds for r in rr[k] if r['active']],[50,95]),active,tot('eff_c'),tot('eff_p'),tot('cross_same')]
    for k in ('bc','pair'):
        res[k]=np.mean([res[k+str(i)] for i in range(6)],0).tolist()
        sc[k]=np.mean([sc[k+str(i)] for i in range(6)],0)
    for k in ('Common','RSMA','bc','pair'):print(k,np.round(res[k],4))
    for k in ('Common','RSMA','bc'):
        d=sc['pair']-sc[k];m=d.mean(0);half=t.ppf(.975,n-1)*d.std(0,ddof=1)/np.sqrt(n)
        res['vs_'+k]=dict(mean=m.tolist(),lo=(m-half).tolist(),hi=(m+half).tolist(),per_scene=d.tolist())
        print(k,res['vs_'+k])
    for i in range(6):
        z=res[f'pair{i}']
        print(i,z[0]-res['Common'][0],z[4]/z[9],z[6])
    if not (D/'summary.json').exists():store(D/'summary.json',res)
    else:assert res==read(D/'summary.json')
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):
        dest,ids=(a.OUT/'watch05',P['order'][5:15]) if '--batch05' in sys.argv else (D,P['order'][:5])
        if '--report' in sys.argv:report(dest,ids)
        else:run(dest,ids)
