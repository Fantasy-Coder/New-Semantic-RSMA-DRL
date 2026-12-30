"""Locate unresolved requests in existing logs, without another model run."""
from collections import Counter
import json
from pathlib import Path

D=Path(__file__).parent/'audit/qos_screen'
def audit():
    frames=json.loads((D/'events.json').read_text())
    misses=[];early=Counter();late=Counter();first=Counter()
    for f in frames:
        idx={(x['method'],x['seed']):x['events'] for x in f['replay']}
        assert len(idx)==21
        for i in range(6):
            for r,k5,k2 in zip(f['requests'],idx['pair_v2_K5r',i],idx['pair_v2_K2r',i],strict=True):
                t=k5['first'] or 6
                first[str(k5['level'])]+=1
                if t==1 and k2['first']!=1:early[f['scene']]+=1
                if t==6 and k2['first']:late[f['scene']]+=1
                if t==6:
                    misses.append(dict(scene=f['scene'],seed=i,car=r['car'],obj=r['obj'],
                        points=r['local_points'],status=k5['status'],attempts=k5['attempt'],
                        received=k5['rx'],k2_first=k2['first'],fits=f['common']['fits']))
    sm=json.loads((D/'summary.json').read_text())
    assert len(misses)==sm['methods']['pair_v2_K5r']['all']['curve'][-1]['miss']
    result=dict(by_scene=dict(Counter(r['scene'] for r in misses)),
                unique_pairs=len({(r['scene'],r['car'],r['obj']) for r in misses}),
                slot1_only_k5=dict(early),slot5_only_k2=dict(late),first_level=dict(first),
                lost_any=sum(r['attempts']!=r['received'] for r in misses),
                late_partial=sum(bool(r['attempts']) and r['attempts'][0][0]==5 for r in misses))
    print(result)
    p=D/'misses.json'
    data=json.dumps(dict(**result,records=misses),indent=2)
    if p.exists():assert p.read_text()==data
    else:p.write_text(data)
if __name__=='__main__':audit()
