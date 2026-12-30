from pathlib import Path
import json,numpy as np
from scipy.stats import spearmanr
D=Path('downlink/audit')
def read(k):return json.loads((D/k/'round0.json').read_text())
r=read('watch01');q=read('watch03')
key=lambda x:(x['sc'],x['fr'],x['slot'])
def table(rows):return {key(x):x for x in rows}
assert {key(x):x['driving'] for x in r['Common']}=={key(x):x['driving'] for x in q['Common']}
r.update(q)
keys=sorted(table(r['Common']))
out={}
for k in ['Common','RSMA']+[f'{a}{i}' for i in range(6) for a in ('bc','pair')]:
    v=table(r[k]);assert sorted(v)==keys and len(keys)==525
    out[k]=np.array([[100*v[j]['driving'],int(v[j]['stats'].get('sent_c',0)>0 and v[j]['stats'].get('sent_p',0)>0),v[j]['stats'].get('eff_p',0),100*v[j]['near']] for j in keys]).reshape(21,5,5,4).mean(2)
for k in ('bc','pair'):out[k]=np.mean([out[k+str(i)] for i in range(6)],axis=0)
gap=(out['RSMA']-out['pair']).mean(1)
print('Spearman mixed deficit vs utility deficit',spearmanr(gap[:,1],gap[:,0]))
print('private delta vs near delta',spearmanr(*(out['pair']-out['bc']).mean(1)[:,2:].T))
print('sc,math-pair,mixed deficit',[(keys[i*25][0],round(x[0],3),round(x[1],2)) for i,x in enumerate(gap)])
d=D/'watch06';d.mkdir(exist_ok=True)
data={'keys':keys[::5],'frames':{k:v.reshape(-1,4).tolist() for k,v in out.items()}}
if not (d/'frames.json').exists():(d/'frames.json').write_text(json.dumps(data))
