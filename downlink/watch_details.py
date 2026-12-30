"""Read-only scene and vehicle-stratum analysis. Outputs are append-only."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.stats import t
from .hppo_gae import ROOT
D=Path(__file__).parent/'audit'/('watch04' if '--pilot' in sys.argv else 'watch05')
def read(name):return json.loads((D/name).read_text())
plan=read('plan.json')
ids=plan['ids'] if 'ids' in plan else plan['order'][:5]
counts={(r['scene_index'],r['frame']):len(r['sensors'])-1 for r in map(json.loads,(ROOT/'frames.jsonl').open()) if r['scene_index'] in ids and r['split']=='train'}
rounds=[read(f'round{i}.json') for i in range(3)]
z=rounds[0]
assert len(z)==14 and all(len(v)==25*len(ids) for v in z.values())
def size(r):return counts[r['sc'],r['fr']]
def vals(rows):
    return 100*np.mean([r['driving'] for r in rows])
def details(k,pred):
    keys=[k+str(i) for i in range(6)] if k in ('pair','bc') else [k]
    stats=[]
    for key in keys:
        v=[r for r in z[key] if pred(r)]
        ms=[r['ms'] for rr in rounds for r in rr[key] if r['active'] and pred(r)]
        both=[r for r in v if r['stats'].get('sent_c',0)>0 and r['stats'].get('sent_p',0)>0]
        assert all(r['mode']=='M' and not r['fallback'] for r in both)
        def tot(m):return sum(r['stats'].get(m,0) for r in v)
        def private(m):return 100*tot(m+'_p')/max(1,tot(m+'_p')+tot(m+'_c'))
        stats.append([vals(v),len(both),private('sent'),private('eff'),sum(r['fallback'] for r in v),*np.percentile(ms,[50,95]),sum(r['active'] for r in v)])
    return np.mean(stats,0).tolist()
def group(pred):
    return {k:details(k,pred) for k in ['Common','RSMA','bc','pair']}
out={'by_size':{},'by_scene':{},'all':group(lambda r:True)}
for n in sorted({size(r) for r in z['Common']}):
    out['by_size'][n]=group(lambda r:size(r)==n)
    print(n,'snapshots',sum(size(r)==n for r in z['Common'])//5)
    for k,v in out['by_size'][n].items():print(k,np.round(v,3))
for s in ids:
    out['by_scene'][s]=group(lambda r:r['sc']==s)
for k in ('Common','bc','RSMA'):
    d=np.array([[vals([r for r in z['pair'+str(i)] if r['sc']==s])-vals([r for r in z['bc'+str(i) if k=='bc' else k] if r['sc']==s]) for s in ids] for i in range(6)])
    diff=d.mean(0)
    assert np.allclose(diff,np.array(read('summary.json')['vs_'+k]['per_scene'])[:,0])
    out[k]=dict(delta=d.tolist(),by_scene=diff.tolist(),by_seed=d.mean(1).tolist(),wins=int((diff>0).sum()),without_best=float(np.delete(diff,diff.argmax()).mean()))
    print(k,np.round(diff,5),np.round(d.mean(1),5),out[k]['without_best'])
print('all',out['all'])
path=D/'detail.json'
if path.exists():assert read(path.name)==json.loads(json.dumps(out))
else:path.write_text(json.dumps(out,allow_nan=False,indent=2))
