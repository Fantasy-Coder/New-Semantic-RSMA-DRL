"""Train-only motion audit. Token matching is an ideal tracking assumption."""
import json
import numpy as np
from .joint_screen import ROOT, sensor_pose, load_annotations_for_tokens
from .ppo_data import read

def motion(groups):
    keys={(s['sc'],s['fr']-j) for g in groups for s in g for j in (0,1)}
    frames={(r['scene_index'],r['frame']):r for r in map(json.loads,(ROOT/'frames.jsonl').open())
            if r['split']=='train' and (r['scene_index'],r['frame']) in keys}
    by,bad=load_annotations_for_tokens([r['sample_token'] for r in frames.values()])
    out={}
    for g in groups:
        sc,t=g[0]['sc'],g[0]['fr']
        r,p=frames[sc,t],frames[sc,t-1]
        assert r['raw_timestamp']-p['raw_timestamp']==1
        rs=sensor_pose(r['sensors']['0'])[:2,3]
        prev={a['instance_token']:a for a in by[p['sample_token'].encode()]}
        ann=[a for a in by[r['sample_token'].encode()] if a['instance_token'] not in bad
             and np.linalg.norm(a['translation'][:2]-rs)<=120]
        for s,i in zip(g,[i for i in r['sensors'] if i!='0'],strict=True):
            car=sensor_pose(r['sensors'][i])[:2,3]
            if not np.allclose(car-rs,s['xy']):
                assert not s['o']
                out[f'fix/{sc}/{t}/{i}']=(car-rs).tolist()
            v=(car-sensor_pose(p['sensors'][i])[:2,3])/.2
            for k,o in s['o'].items():
                a=ann[k]; b=prev.get(a['instance_token'])
                d=a['translation'][:2]-car
                assert np.linalg.norm(d)<36
                u=None
                if b and a['prev']==b['token']:
                    u=(np.array(a['translation'][:2])-b['translation'][:2])/.2-v
                out[f'{sc}/{t}/{i}/{k}']=[d.tolist(),None if u is None else u.tolist()]
            s['car']=i
        out[f'{sc}/{t}']=[s['car'] for s in g]
    return out
if __name__=='__main__':
    data=motion(read('train')[1])
    (ROOT/'tmp_motion_audit.json').write_text(json.dumps(data))
    print(len(data))

