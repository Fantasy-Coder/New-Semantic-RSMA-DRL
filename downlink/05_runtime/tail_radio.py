"""Independent DEV information counterfactual and archived holdout counts."""
import json,gzip
from collections import Counter
import numpy as np
from .tail_ff import p,d,out,setup,a

def count(es):
    c=Counter()
    for e in es:
        for x in e['req_events']:
            t=x['first_done_t']
            c['n']+=1
            if t is not None:
                c['done']+=1
                c['two']+=int(t<2)
            elif x['decode_fail_in_t']:c['decode']+=1
            elif x['partial_in_t']:c['partial']+=1
            else:
                assert not x['attempted_in_t']
                c['unscheduled']+=1
    assert c['n']==sum(c[k] for k in ['done','decode','partial','unscheduled'])
    return dict(c)

def exact(g,H,e,rng):
    return H,np.zeros((len(g),1)),np.repeat(H[None],24,axis=0)

def main():
    model,cases,job,ref=setup()
    rows=[]
    summary={}
    for arm in ['late','early']:
        orig=[];perfect=[];changes=Counter()
        for g,slots in cases:
            sc,fr=g[0]['sc'],g[0]['fr']
            e=ref[sc,fr,arm]['ep']
            oracle=[(G.copy(),G,exact) for H,G,post in slots]
            b,_,h=p.run_case(model,(g,oracle),job,arm)
            del b['slot_ms']
            assert all(b[k]==e[k] for k in ('objects','req_cars'))
            for x,y in zip(e['req_events'],b['req_events'],strict=True):
                changes[str((x['first_done_t'] is not None,y['first_done_t'] is not None))]+=1
            rows.append([arm,b,h])
            orig.append(e);perfect.append(b)
        summary[arm]=dict(original=count(orig),perfect=count(perfect),pairs=dict(changes))
    archive=p.load(a.OUT/'urllc_joint_confirm37/raw.json.gz')
    for arm in ('SS','SF','FF'):
        es=[e for e,_ in archive['episodes'] if e['method']=='K5r' and e['arm']==arm]
        assert len(es)==1110
        summary['37_'+arm]=count(es)
    print(summary)
    with gzip.open(out/'oracle.json.gz','xt',encoding='utf8') as f:
        json.dump(rows,f,default=lambda x:x.item())
    (out/'radio.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    x,y,z=d.single()
    with x,y,z:main()
