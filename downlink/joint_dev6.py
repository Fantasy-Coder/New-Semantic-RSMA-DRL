"""Run each training arm once, then evaluate without concurrent training."""
import sys, copy, json, gzip
from unittest.mock import patch
import numpy as np
import torch
from . import joint_ablation_p1_fix as f
from .joint_ablation_p1_fix import j, dv, a, ARMS

D = a.OUT/'joint_dev6'
FULL = 'full_nofb'

def train(v):
    assert v in ARMS and v != FULL
    pol,allowed=ARMS[v]
    model,dev=dv.dev()
    gs=j.build_train_groups(model,j.fit_level4_predictor() if v==f.POINT else None,v)
    assert not {g[0]['sc'] for g in gs} & {g[0]['sc'] for g in dev}
    path=j.OUT/f'demo_{v}.pt'
    demo=torch.load(path,weights_only=True)
    assert all(int(j.h.MT[k]) in allowed for k in demo[1])
    with patch.object(j,'OUT',D):
        for seed in range(1,6):
            meta=D/f'{v}_{seed}.json'
            if meta.exists():
                assert dv.read(meta)['hash']==dv.digest(D/f'pair_{v}_s{seed}.pt')
                continue
            bc,t=j.train_bc(demo,v,allowed,seed)
            _,info=j.train_paired_ppo(bc,gs,v,pol,allowed,seed)
            assert len(dv.read(D/f'train_{v}_s{seed}.json'))==24
            dv.save(meta,dict(bc_sec=t,ppo=info,teacher=dv.digest(path),
                              hash=dv.digest(D/f'pair_{v}_s{seed}.pt')))

def main():
    l,n,p=dv.single()
    with l,n,p:
        assert a.ar.phy.PT==j.EXPECTED_PT and a.ar.N==j.EXPECTED_NOISE
        if sys.argv[1]=='eval': evaluate()
        else: train(sys.argv[1])

def evaluate():
    model,groups=dv.dev()
    m4=j.fit_level4_predictor()
    manifest=dv.read(dv.D/'manifest.json')['weights']
    old=dv.read(f.OUT/'summary.json')
    frozen=dv.read(dv.D/'rows.json')['pair_v2_K5r']
    nets,refs,hashes={},{},{}
    for kind,s,path in dv.paths():
        if kind!='pair_v2': continue
        assert dv.digest(path)==manifest[path.relative_to(a.OUT).as_posix()]
        refs[s]={(r[0],r[1],0,1,r[4]):r for r in frozen if r[2]==s and r[3]==1}
        assert len(refs[s])==525
        for v in ARMS:
            p=path if v==FULL else (D if s else j.OUT)/f'pair_{v}_s{s}.pt'
            digest=dv.digest(p)
            if not s: assert digest==old['weights'][v]
            elif v!=FULL:
                meta=dv.read(D/f'{v}_{s}.json')
                assert digest==meta['hash'] and meta['teacher']==dv.digest(j.OUT/f'demo_{v}.pt')
            hashes[p.name]=digest
            nets[s,v]=dv.network(p)
    assert len(nets)==24
    dv.save(D/'manifest.json',hashes) if not (D/'manifest.json').exists() else None
    assert hashes==dv.read(D/'manifest.json')
    apply=a.apply
    def account(*args):
        result=apply(*args)
        log.append([int(result[2].get('eff_'+suffix,0)) for suffix in ('c','p')])
        return result
    with patch.object(a,'apply',account):
        for v in ARMS:
            log=[]
            f.replay([],copy.deepcopy(groups[:2]),model,m4,nets[0,v],v,*ARMS[v])
        for rnd in range(3):
            for s in range(6):
                dest=D/f'round{rnd}_seed{s}.json.gz'
                if dest.exists(): continue
                gs={v:copy.deepcopy(groups) for v in ARMS}
                batch={v:[] for v in ARMS}
                for i,g in enumerate(groups):
                    order=list(ARMS)
                    ix=(i+rnd+s)%4
                    for v in order[ix:]+order[:ix]:
                        log=[]
                        rows=[]
                        res=f.replay(rows,[gs[v][i]],model,m4,nets[s,v],v,*ARMS[v],
                            reconcile_frozen=refs[s] if v==FULL else None)
                        assert len(log)==len(rows)==5
                        res.update(scene=int(g[0]['sc']),frame=int(g[0]['fr']),
                            cars=len(g),eff_c=sum(x[0] for x in log),eff_p=sum(x[1] for x in log))
                        batch[v].append(dict(metrics=res,slots=rows))
                for v,items in batch.items():
                    rows=[x for item in items for x in item['slots']]
                    if rnd:
                        with gzip.open(D/f'round0_seed{s}.json.gz','rt') as src:
                            first=json.load(src)[v]
                        f.compare([x for item in first for x in item['slots']],rows)
                        for b,c in zip(items,first,strict=True):
                            for k,val in b['metrics'].items():
                                if not k.endswith('_ms'): assert val==c['metrics'][k],(s,v,k)
                    if s==0:
                        with gzip.open(f.OUT/f'{v}_0.json.gz','rt') as src:
                            f.compare(json.load(src),rows)
                        assert abs(np.mean([b['metrics']['u100'] for b in items])-old['results'][v]['u100'])<1e-10
                with gzip.open(dest.with_suffix('.partial'),'wt',encoding='utf8') as file:
                    json.dump(batch,file,allow_nan=False)
                dest.with_suffix('.partial').rename(dest)
                print('verified round',rnd,'seed',s,flush=True)

if __name__=='__main__': main()
