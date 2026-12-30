"""Read-only consistency check and six-seed pooled paired development results."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
base=Path(__file__).parent/'audit'
def read(k):return json.loads((base/k).read_text())
z=read('watch01/round0.json');other=read('watch03/round0.json')
def values(rows):
    assert len(rows)==525
    return np.array([[100*np.mean([r[k] for r in rows if r['sc']==sc and r[k]!=None]) for k in ('driving','iou','near')] for sc in sorted({r['sc'] for r in rows})])
assert np.array_equal(values(z['Common']),values(other['Common']))
z.update(other)
times=read('watch01/timing.json')|read('watch03/summary.json')
for k in ('bc','pair'):
    print(k,np.mean([times[k+str(i)] for i in range(6)],0))
for k in ('bc','Common','RSMA'):
    raw=np.array([values(z['pair'+str(i)])-values(z['bc'+str(i) if k=='bc' else k]) for i in range(6)])
    d=raw.mean(0);assert d.shape==(21,3)
    m=d.mean(0);h=t.ppf(.975,20)*d.std(0,ddof=1)/np.sqrt(21)
    print('pair minus',k,m,m-h,m+h,'wins',(d>0).sum(0),'seed wins',(raw.mean(1)>0).sum(0))
