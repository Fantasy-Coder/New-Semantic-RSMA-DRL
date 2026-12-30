import json
from pathlib import Path
import numpy as np
D=Path(__file__).parent/'audit'/'watch08'
read=lambda f:json.loads(f.read_text())
rows=[]
for f in sorted(D.glob('scene*.json')):
    key=lambda r:(r['s'],r['f'],r['i'],r['t'])
    prev={key(r):r for r in read(D.parent/'watch07'/f.name)}
    for r in read(f):
        p=prev.pop(key(r))
        assert r['old']==p['old'] and p['ids']==r['ids']
        if r['ids']:assert (p['matches']==1)==(r['ids']==r['eligible'])
        if r['changed']:assert set(r['selected'])==set(r['ids'])-{r['removed']}
        else:assert r['old']==r['new']
        rows.append(r)
    assert not prev
assert len(rows)==3150
def stats(v):
    z=np.array([r['new'][0]-r['old'][0] for r in v]);y=np.array([r['own'] for r in v])
    return dict(n=len(v),delta=float(z.mean()),win=int(sum(z>1e-10)),loss=int(sum(z< -1e-10)),own=float(y.mean()),own_win=int(sum(y>1e-10)),own_loss=int(sum(y< -1e-10)),back=[sum(r[k][4] for r in v) for k in ('old','new')])
out={}
for label,fn in [('eligible',lambda r:len(r['ids'])>=2),('changed',lambda r:r['changed']),('recovered',lambda r:r['old'][4] and r['changed']),('feasible_changed',lambda r:not r['old'][4] and r['changed'])]:
    out[label]=stats([r for r in rows if fn(r)])
for k in ['old','new']:
    c,p=[sum(r[k][i] for r in rows) for i in (5,6)]
    out[k]=dict(common=c,private=p,private_share=p/(p+c),fallback=sum(r[k][4] for r in rows)/sum(r['active'] for r in rows))
print(out)
dest=D/'checks.json'
if dest.exists():assert read(dest)==out
else:dest.write_text(json.dumps(out,indent=2))
print(read(D/'summary.json')['all'])
