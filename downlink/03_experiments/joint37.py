"""Evaluation only, frozen joint-dev6-v1 checkpoints."""
import sys, copy, json, gzip
from unittest.mock import patch
import numpy as np
import torch
from . import joint_ablation_p1_fix as f
from .joint_ablation_p1_fix import j, dv, a, ARMS


FULL = 'full_nofb'


from .unified_final37 import load_unified_holdout37
D=a.OUT/'joint37'
def main():
    l,n,p=dv.single()
    with l,n,p:
        assert a.ar.phy.PT==j.EXPECTED_PT and a.ar.N==j.EXPECTED_NOISE
        evaluate()

def evaluate():
    model,m4,groups,ids=load_unified_holdout37()
    old=dv.read(f.OUT/'summary.json')
    frozen={(r['seed'],r['scene'],r['frame']):r for r in dv.read(a.OUT/'unified_final37/part_c_records.json')['pair_v2_K5r']['orig']}
    assert len(frozen)==1110
    nets,hashes={},{}
    for kind,s,path in dv.paths():
        if kind!='pair_v2': continue
        for v in ARMS:
            p=path if v==FULL else (a.OUT/'joint_dev6' if s else j.OUT)/f'pair_{v}_s{s}.pt'
            digest=dv.digest(p)
            if not s: assert digest==old['weights'][v]
            elif v!=FULL:
                meta=dv.read(a.OUT/'joint_dev6'/f'{v}_{s}.json')
                assert digest==meta['hash'] and meta['teacher']==dv.digest(j.OUT/f'demo_{v}.pt')
            hashes[p.name]=digest
            nets[s,v]=dv.network(p)
    assert len(nets)==24 and hashes==dv.read(a.OUT/'joint_dev6/manifest.json')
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
                            reconcile_frozen=None)
                        assert len(log)==len(rows)==5
                        res.update(scene=int(g[0]['sc']),frame=int(g[0]['fr']),
                            cars=len(g),eff_c=sum(x[0] for x in log),eff_p=sum(x[1] for x in log))
                        batch[v].append(dict(metrics=res,slots=rows))
                for v,items in batch.items():
                    rows=[x for item in items for x in item['slots']]
                    if rnd:
                        with gzip.open(D/f'round0_seed{s}.json.gz','rt') as src:
                            first=json.load(src)[v]

                        assert len(rows)==925
                        for b,c in zip(items,first,strict=True):
                            for x,y in zip(b['slots'],c['slots'],strict=True):
                                assert all(x[k]==y[k] for k in x if k!='ms')
                            for k,val in b['metrics'].items():
                                if not k.endswith('_ms'): assert val==c['metrics'][k],(s,v,k)
                    if v==FULL:
                        for item in items:
                            m=item['metrics']
                            r=frozen[s,m['scene'],m['frame']]
                            for k,t in zip(('u100','glob_iou','near_iou','eff_c','eff_p','dual_tx','dual_rx','req_tot'),('U','glob','near','eff_c','eff_p','dual_tx','dual_rx','n_req')):
                                assert abs(m[k]-r[t])<1e-9,(s,m,k,r[t])
                            assert m['req_ok']==r['by_slot'][-1]
                with gzip.open(dest.with_suffix('.partial'),'wt',encoding='utf8') as file:
                    json.dump(batch,file,allow_nan=False)
                dest.with_suffix('.partial').rename(dest)
                print('verified round',rnd,'seed',s,flush=True)

if __name__=='__main__': main()

