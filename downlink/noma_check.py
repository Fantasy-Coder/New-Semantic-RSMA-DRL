"""Rebuild only NOMA-2U, retaining the historical Step 1 report."""
import json,collections
from unittest.mock import patch
from threadpoolctl import threadpool_limits
import numpy as np
from . import step2a as a

def main():
    m,gs=a.data()
    old=json.loads((a.OUT/'stage3_step1_fixed_results.json').read_text())
    rows=[]
    for g,r in zip(gs,old,strict=True):
        assert (g[0]['sc'],g[0]['fr'])==(r['sc'],r['fr'])
        a.encode(m,g)
        state=a.empty(g);ledger={};counts=collections.Counter();iou=[];near=[]
        for t,(H,G,post) in enumerate(a.slots(g)):
            with patch.object(a.ar,'posterior',post):
                raw=a.ref.build_noma_candidates_fair(g,H,.02,a.seed(g,t),a.RES)
            cand,_=a.fast(g,H,post,t,'N')
            act=a.select(g,state,'N',cand)
            assert act==a.select(g,state,'N',raw)
            if act:
                for size,items,_ in act[1]:
                    assert len(items)==len({(u,k) for u,k,*_ in items})
                a.wire(g,act)
            state,ledger,st=a.apply(state,ledger,act,'N',cand[act[2]] if act else None,G,t)
            counts.update(st)
            vals=[a.ref.score_std_and_near15(s,d) for s,d in zip(g,state[0])]
            iou.append([v[0] for v in vals])
            near.append(np.mean([v[1] for v in vals if v[1] is not None]))
        arr=np.array(iou)
        rows.append(dict(sc=r['sc'],fr=r['fr'],slot_mean=arr.mean(1).tolist(),car_mean=arr.mean(0).tolist(),overall=arr.mean(),near15_mean=np.mean(near),stats=dict(counts)))
    print('NOMA corrected',len(rows),np.mean([z['overall'] for z in rows]),np.mean([z['near15_mean'] for z in rows]))
    (a.OUT/'noma_corrected.json').write_text(json.dumps(rows))
if __name__=='__main__':
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
