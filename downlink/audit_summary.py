"""Summarize paired differences at the scene level."""
import json
import numpy as np
from scipy.stats import t
from pathlib import Path
root=Path(__file__).parent/'audit'
data=json.loads((root/'requests.json').read_text())
radio=json.loads((root/'physical.json').read_text())
rows=list(map(json.loads,(root/'packets.jsonl').open()))
assert len(rows)==105*5*5*3
def ci(x):
    x=np.asarray(x).reshape(21,5).mean(1)
    d=t.ppf(.975,20)*x.std(ddof=1)/np.sqrt(21)
    return np.round([x.mean(),x.mean()-d,x.mean()+d],5),int((x>1e-9).sum()),int((x< -1e-9).sum())
for name in ['base','feedback']:
    u=[i for r in data for i in r[name]['users']]
    rec=[x for i in u for x in i['records']]
    print(name,'car: n, bits, fb, mean and quantiles',np.round(np.mean([[len(i['records']),i['bits'],i['feedback_bits']] for i in u],0),2),np.percentile([i['bits'] for i in u],[10,50,90]),'box/hull',np.bincount([x[1] for x in rec]),'empty',sum(not i['records'] for i in u))
    print('union, exclusive',np.mean([[r[name]['total'],r[name]['exclusive']] for r in data],0))
for e in [0,.02,.04,.06,.08,.1]:
    z=[r for r in radio if r['robust'] and r['e']==e]
    a=np.array([r['good'] for r in z])
    print('R1',e,a.mean(0).round(2),ci(a[:,3]-a[:,2]))
    if e==.1:print('robust minus nominal',ci(a[:,3]-np.array([r['good'][3] for r in radio if not r['robust']])))
    if e not in (0,.02,.1):continue
    scores={}
    for tag in ['Common','SDMA','Switch','RSMA','noFeedback']:
        z=[r for r in rows if r['tag']==tag and r['e']==e]
        assert [(r['sc'],r['t']) for r in z[::5]]==[(r['sc'],r['t']) for r in data]
        a=100*np.array([np.mean(r['iou']) for r in z]).reshape(105,5)
        scores[tag]=a.mean(1)
        print('R2',tag,round(a.mean(),4),a.mean(0).round(3),'bits',round(sum(r['bits'] for r in z)/105),'C/P/M/split',*[sum(r['mode']==m for r in z) for m in 'CPM'],sum(r['split'] for r in z))
        if tag in ('Switch','RSMA'):
            print('refined independent',np.mean([r['independent'] for r in z[::5]]),'mixed',sum(0<r['alpha_ind']<1 for r in z[::5]))
    for tag in ['Common','SDMA','Switch','noFeedback']:print('RSMA minus',tag,ci(scores['RSMA']-scores[tag]))
