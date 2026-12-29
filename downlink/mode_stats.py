import collections,json
from pathlib import Path
import numpy as np
from scipy.stats import t
p=Path(__file__).parent/'audit/hppo_pilot'
rows=json.loads((p/'mode_check.json').read_text())
def stats(keys):
    z=[(r['sc'],r['t'],r[k]) for r in rows for k in keys]
    sc,slot,rec=zip(*z)
    sc=np.array(sc);slot=np.array(slot)
    ms=np.array([v['ms'] for v in rec])
    pick=np.array([v['pick'] for v in rec])
    c=np.array([v['actual']['C'] for v in rec])
    y=np.array([v['actual'][v['pick']] for v in rec])
    hi=np.array([max(v['actual'].values()) for v in rec])
    change=pick!='C';possible=hi>c+1e-9
    def ci(x):
        a=np.array([x[sc==j].mean() for j in np.unique(sc)])
        h=t.ppf(.975,len(a)-1)*np.std(a,ddof=1)/np.sqrt(len(a))
        return [a.mean(),a.mean()-h,a.mean()+h]
    def quant(a):return np.percentile(a,[50,95]).tolist()
    return dict(n=len(rec),modes=dict(collections.Counter(pick)),available={k:sum(k in v['actual'] for v in rec) for k in 'CPM'},
        C=c.mean(),chosen=y.mean(),oracle=hi.mean(),delta_scene_ci=ci(y-c),
        matches=int((hi-y<1e-9).sum()),possible=int(possible.sum()),hit=int(((hi-y<1e-9)&possible).sum()),
        wins=int((y>c+1e-9).sum()),losses=int((y<c-1e-9).sum()),
        by_mode={k:[int((pick==k).sum()),int(((pick==k)&(y>c+1e-9)).sum()),int(((pick==k)&(y<c-1e-9)).sum())] for k in 'PM'},
        three=sum(len(v['actual'])==3 for v in rec),
        first_delta=(y-c)[slot==0].mean(),later_delta=(y-c)[slot!=0].mean(),
        ms=quant(ms),first=quant(ms[slot==0]),later=quant(ms[slot!=0]))
d={k:stats([k]) for k in ['search','0','1','2']}
d['pooled']=stats(['0','1','2'])
(p/'mode_summary.json').write_text(json.dumps(d,indent=2))
for k in ('pooled','search'):print(k,d[k])
for k in '012':print(k,d[k]['chosen'],d[k]['ms'],d[k]['modes'],d[k]['delta_scene_ci'])
