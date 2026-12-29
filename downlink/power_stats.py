import json,numpy as np
from pathlib import Path
from scipy.stats import t
r=json.loads((Path(__file__).parent/'audit/hppo_pilot/power_audit.json').read_text())
def arr(k):return np.array([x[k] for x in r],float)
def ci(d):
 s=arr('sc');m=np.array([d[s==i].mean() for i in np.unique(s)])
 h=t.ppf(.975,len(m)-1)*m.std(ddof=1)/np.sqrt(len(m))
 return np.round([m.mean(),m.mean()-h,m.mean()+h],5)
c=arr('C');o=arr('original');m=arr('M')
print('extra',arr('extra').sum(),'mixed',sum(x['mode']=='M' for x in r),'M extra',sum(x['extra'] and x['mode']=='M' for x in r))
for k in ['C','original','base','uniform8','symmetric8','dense']:
 d=arr(k);d=np.where(np.isnan(d),c,d)
 print(k,d.mean(),ci(d-o),sum(d>o+1e-10),sum(d<o-1e-10))
print('base vs common',np.mean(arr('base')-c))
for k in ['frozen','narrow','broad','uniform','beta_half']:
 y=np.array([x[k][0] for x in r],float);b=np.array([x[k][1] for x in r],float)
 valid=np.isfinite(y);y=np.where(valid,y,c[:,None]);b=np.where(np.isfinite(b),b,c)
 target=c+.9*(m-c);idx=m>c+1e-10
 hit=y[idx]>=target[idx,None]
 print(k,np.round([valid.mean(),y.mean(),(y>c[:,None]+1e-10).mean(),hit.mean(),hit.any(1).mean(),(b[idx]>=target[idx]).mean(),b.mean()],5),ci(b-o))
