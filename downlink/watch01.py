"""Development only. Atomic per-round checkpoint files, never overwrite."""
import json,sys,os
import numpy as np
import torch
from scipy.stats import t
from threadpoolctl import threadpool_limits
from unittest.mock import patch
from . import hppo_eval as ev,bc_hppo as b,paired_ppo as p
from .hppo_gae import Policy,MT,observe,TRAIN,a,draws
OUT=a.OUT/'watch01'
def save(name,v):
    path=OUT/name
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,default=lambda x:x.item(),allow_nan=False))
    tmp.rename(path)
def read(path):return json.loads(path.read_text())
def load(k,i):
    net=Policy()
    net.load_state_dict(torch.load((p.OUT if k=='pair' else b.OUT)/f'{k}{i}.pt',weights_only=True))
    return net.eval()
def swap(i):
    bc,ft=load('bc',i),load('pair',i)
    def call(x,greedy):
        assert greedy
        j=ft(x,greedy=True)[0]
        with patch_mode(bc,MT[j]):
            out=bc(x,greedy=True)
        assert torch.equal(MT[out[0]],MT[j])
        return out
    return call
def patch_mode(net,m):
    return net.mode.register_forward_hook(lambda mod,args,out:torch.full_like(out,-1e9).scatter_(1,m[:,None].long(),0.))
def sig(rows):
    return {(r['sc'],r['fr'],r['slot']):(r['driving'],r['iou'],r['near'],r['stats'],r['mode'],r['fallback']) for r in rows}
def run():
    OUT.mkdir(exist_ok=True)
    model,gs=a.data()
    assert not set(TRAIN)&{g[0]['sc'] for g in gs} and len(gs)==105
    agents={'RSMA':None,'Common':None}
    agents.update({k+str(i):load(k,i) for k in ('bc','ft','pair') for i in range(3)})
    cases=[(g,a.slots(g)) for g in gs]
    for n in sorted(set(map(len,gs))):
        g,d=next(x for x in cases if len(x[0])==n)
        for k,v in agents.items():ev.evaluate(g,d,k,model,v,g[0])
    rng=np.random.default_rng(236)
    for rep in range(3):
        name=f'round{rep}.json'
        rows={k:[] for k in agents}
        for ix in rng.permutation(len(gs)):
            g,d=cases[ix]
            for k in rng.permutation(list(agents)):
                if not (OUT/name).exists():rows[k].extend(ev.evaluate(g,d,k,model,agents[k],g[0]))
        if not (OUT/name).exists():save(name,rows)
        print(name,flush=True)
    check()
    for draw in (201,202,203):
        name=f'swap{draw}.json'
        if (OUT/name).exists():continue
        agents={f'swap{i}':swap(i) for i in range(3)}
        rows={k:[] for k in agents}
        for g in gs:
            d=list(draws(g,draw))
            for k,v in agents.items():rows[k].extend(ev.evaluate(g,d,k,model,v,g[0]))
        save(name,rows)
        print(name,flush=True)
    compare()
def metrics(z):
    z0=z[:525]
    def total(k):return sum(r['stats'].get(k,0) for r in z0)
    return [*[100*np.mean([r[k] for r in z0 if r[k]!=None]) for k in ('driving','iou','near')],
      sum(r['mode']=='M' for r in z0),sum(r['stats'].get('sent_c',0)>0 and r['stats'].get('sent_p',0)>0 for r in z0),
      100*sum(r['fallback'] for r in z0)/sum(r['active'] for r in z0),
      100*total('eff_p')/(total('eff_c')+total('eff_p')),*np.percentile([r['ms'] for r in z if r['active']],[50,95])]
def interval(z):
    d=z.mean(0);m=d.mean(0);h=t.ppf(.975,20)*d.std(0,ddof=1)/np.sqrt(21)
    return dict(mean=m,lo=m-h,hi=m+h,seeds=z.mean(1).tolist(),wins=int((d>0).sum()))
def check():
    rounds=[read(OUT/f'round{i}.json') for i in range(3)]
    old=read(b.OUT/'round0.json');old.update(read(p.OUT/'deploy.json'))
    old['Common']=old['hppo0']
    res={};scores={}
    for k,z in rounds[0].items():
        assert len(sig(z))==525 and all(sig(z)==sig(r[k]) for r in rounds)
        assert sig(z)==sig(old[k]),k
        res[k]=metrics(sum([r[k] for r in rounds],[]))
        scores[k]=np.array([100*np.mean([r['driving'] for r in z if r['sc']==s]) for s in sorted({r['sc'] for r in z})])
    for k in ('bc','ft','pair'):
        res[k]=np.mean([res[k+str(i)] for i in range(3)],0).tolist()
        res[k+'-Common']=interval(np.stack([scores[k+str(i)]-scores['Common'] for i in range(3)]))
    if not (OUT/'timing.json').exists():save('timing.json',res)
    for k in ('RSMA','Common','bc','ft','pair'):print(k,np.round(res[k],4),flush=True)
def compare():
    old=read(p.OUT/'repeat.json')
    prev={(d,s,f,k):v for d,s,f,k,*v in old}
    res={};delta={k:[] for k in ('bc','pair')}
    for d in (201,202,203):
        rows=read(OUT/f'swap{d}.json')
        res[d]=[metrics(z) for z in rows.values()]
        for k in delta:
            delta[k].append([[np.mean([100*r['driving']-prev[d,s,r['fr'],k+str(i)][0] for r in z if r['sc']==s]) for s in sorted({r['sc'] for r in z})] for i,z in enumerate(rows.values())])
    for k,v in delta.items():res[k]=interval(np.mean(v,0));print(k,res[k])
    if not (OUT/'swap.json').exists():save('swap.json',res)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):run()
