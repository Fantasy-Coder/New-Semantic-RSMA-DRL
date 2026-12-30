"""Frozen development replay. Run python -B -m downlink.dev6."""
from pathlib import Path
from unittest.mock import patch
import json, hashlib, platform, sys, collections
import numpy as np
import torch
from scipy.stats import t as student
from threadpoolctl import threadpool_limits
from .alpha_fair import a, episode, TRAIN
from .hppo_gae import Policy

D = a.OUT / 'dev6'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dev():
    split = read(a.OUT/'watch01/split.json')
    model, gs = a.data()
    assert set(TRAIN)==set(split['train']) and not set(TRAIN)&set(split['dev'])
    ids = {(g[0]['sc'],g[0]['fr']) for g in gs}
    assert len(gs)==len(ids)==105 and ids=={(s,f) for s in split['dev'] for f in (10,30,50,70,90)}
    assert not set(split['dev']) & set(read(a.OUT/'watch04/plan.json')['order'])
    return model,gs

def paths():
    for i in range(6):
        yield 'bc',i,a.OUT/('bc_hppo' if i<3 else 'watch03')/f'bc{i}.pt'
        base = a.OUT/'watch12' if i==0 else a.OUT/('watch13' if i<3 else 'watch26')/str(i)
        assert len(read(base/f'train{i}.json'))==24
        yield 'pair_v2',i,base/f'pair{i}.pt'

def network(path):
    net=Policy()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval()

def save(p,obj):
    tmp=p.with_suffix('.partial')
    with tmp.open('x',encoding='utf-8') as f:
        json.dump(obj,f,default=lambda x:x.item(),allow_nan=False)
    tmp.rename(p)

def single():
    torch.set_num_threads(1)
    a.cv2.setNumThreads(1)
    return threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT)

def run():
    model,gs=dev()
    old=read(a.OUT/'watch04/plan.json')['weights']
    jobs=[('Common','Common',None,-1,1,0),('RSMA','RSMA',None,-1,1,0),
          ('heur95_K5r','heur95',None,-1,5,1)]
    hashes={}
    for k,i,path in paths():
        rel=path.relative_to(a.OUT)
        hashes[rel.as_posix()]=digest(path)
        if k=='bc': assert hashes[rel.as_posix()]==old[str(rel).replace('/','\\')]
        net=network(path)
        for K in [2,5]: jobs.append((f'{k}_K{K}r',k,net,i,K,1))
    info=dict(weights=hashes,python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
              numpy=np.__version__,inputs={n:digest(a.ar.ROOT/n) for n in ('tmp_ppo_train','tmp_motion_audit.json')},
              fields='scene frame seed refine slot driving100 global100 near100 active_ms changed sentC sentP effC effP rxC rxP vehicles'.split())
    if not (D/'manifest.json').exists():save(D/'manifest.json',info)
    assert read(D/'manifest.json')==info
    prior={k:{tuple(r[:5]):r for r in v} for k,v in read(a.OUT/'alpha_fair/rows.json').items()}
    rows=collections.defaultdict(list)
    rng=np.random.default_rng(123);warm=set();checked=0
    for n,ix in enumerate(rng.permutation(len(gs))):
        g=gs[ix];slots=a.slots(g)
        if len(g) not in warm:
            for job in jobs:episode(g,slots,model,*job[1:])
            warm.add(len(g))
        for j in rng.permutation(len(jobs)):
            k,*args=jobs[j]
            batch=episode(g,slots,model,*args)
            if args[2]<3:
                for r in batch:
                    prev=prior[k][tuple(r[:5])]
                    assert max(abs(v-w) for idx,(v,w) in enumerate(zip(r,prev,strict=True)) if idx!=8)<1e-10
                    assert (r[8]>0)==(prev[8]>0)
                    checked+=1
            rows[k].extend(batch)
        if n%20==0:print(n+1,'of',len(gs),'checked',checked,flush=True)
    assert checked==15*525
    save(D/'rows.json',rows)

if __name__=='__main__' and not (D/'rows.json').exists():
    lim,noise,power=single()
    with lim,noise,power:run()
