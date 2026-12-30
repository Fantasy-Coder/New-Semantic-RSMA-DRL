"""Verify the one-step receiver intervention against the prior independent replay."""
import json
from pathlib import Path
from collections import Counter
D=Path(__file__).parent/'audit'/'watch07'
read=lambda f:json.loads(f.read_text())
key=lambda r:(r['s'],r['f'],r['t'],r['i'])
rows=[]
for f in sorted(D.glob('scene*.json')):
    prior={key(r):r for r in read(D.parent/'watch06'/f.name)}
    for r in read(f):
        prev=prior.pop(key(r))
        assert all(prev[k]==r[k] for k in ('old','req','ids','active'))
        assert not r['changed'] or len(r['ids'])==len(r['selected']) and r['matches']>1
        rows.append(r)
    assert not prior
assert len(rows)==3150
def stats(v):
    delta=[r['new'][0]-r['old'][0] for r in v]
    return dict(n=len(v),diff=sum(delta)/len(v),win=sum(x>1e-10 for x in delta),loss=sum(x< -1e-10 for x in delta),both=[sum(r[k][3] for r in v) for k in ('old','new')],fallback=[sum(r[k][4] for r in v) for k in ('old','new')])
results={}
for label,pred in [('alternative',lambda r:r['matches']>1),('no_alternative',lambda r:r['matches']==1),('recovered',lambda r:r['old'][4] and not r['new'][4]),('original_feasible_changed',lambda r:not r['old'][4] and r['changed'])]:
    results[label]=stats([r for r in rows if pred(r)])
print(results)
dest=D/'checks.json'
if dest.exists(): assert read(dest)==results
else:dest.write_text(json.dumps(results,indent=2))
