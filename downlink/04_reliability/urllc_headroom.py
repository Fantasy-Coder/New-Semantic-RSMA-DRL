"""Read frozen dev data only. Run python -B -m downlink.urllc_headroom."""
import json
from collections import Counter
from statistics import NormalDist
import numpy as np
from .dev6 import a, single, dev, read, D
from .alpha_fair import reference, utility
from .qos_requests import requests, check_common

out = a.OUT/'urllc_headroom'
def capacity(bits, eps):
    return bits - NormalDist().inv_cdf(1-eps)*np.sqrt(144*(1-2**(-2*bits/144)))/np.log(2)

def probe():
    model, groups = dev()
    old = read(D/'rows.json')
    hist = read(a.OUT/'qos_screen/events.json')
    by = {v['scene']:v for v in hist}
    rows = []
    for g in groups:
        sc = g[0]['sc']
        if g[0]['fr'] != 50:
            continue
        a.encode(model,g)
        slots = a.slots(g)
        req,n = requests(g)
        c = check_common(g,slots[0],req,n)
        assert c == by[sc]['common']
        k = len({r['car'] for r in req})
        b = float(c['min_target_actual'])
        f = float(capacity(b,1e-5/k))
        plans = [a.fast(g,H,post,t,'CPM',legacy8=False) for t,(H,G,post) in enumerate(slots)]
        tab = reference(g)
        paths = {}
        for start in ['CPM','C','P','M']:
            st,led = a.empty(g),{}
            vals=[]
            for t,((H,G,post),(cs,ws)) in enumerate(zip(slots,plans)):
                active=any(o['base'][j]>o['base'][d.get(key,0)] and o['rel']>0 for s,d in zip(g,st[0]) for key,o in s['o'].items() for j in (1,2) if j>d.get(key,0))
                act=a.select(g,st,'CPM' if t else start,cs) if active else None
                if not t and act is None and start!='CPM':
                    break
                st,led,_=a.apply(st,led,act,'CPM',ws[act[2]] if act else None,G,t)
                vals.append(float(100*utility(tab,st[0])))
            if vals:
                paths[start]=vals
        prior=sorted((r[4],r[5]) for r in old['RSMA'] if r[:2]==[sc,50])
        np.testing.assert_allclose(paths['CPM'],[v for _,v in prior],rtol=0,atol=1e-9)
        now=max(paths,key=lambda x:paths[x][0])
        best=max(paths,key=lambda x:sum(paths[x]))
        rows.append(dict(scene=sc,users=k,bits=n*144,shannon=b,fbl=f,paths=paths,now=now,best=best,
                         serial=[5+sum(r[8] for r in old['pair_v2_K5r'] if r[:3]==[sc,50,i]) for i in range(6)]))
    assert len(rows)==len(by)==21
    times={}
    with (a.ar.ROOT/'frames.jsonl').open() as src:
        for line in src:
            v=json.loads(line)
            if v['split']=='train' and v['scene_index'] in by and 49<=v['frame']<=51:
                times.setdefault(v['scene_index'],{})[v['frame']]=v['raw_timestamp']
    gaps=[times[s][i+1]-times[s][i] for s in by for i in (49,50)]
    print('timestamp increments',Counter(gaps))
    print('serial P50/P95/max ms',np.percentile([r['serial'] for r in rows],[50,95,100]))
    for key in ('shannon','fbl'):
        print(key,'bits P10/P50/P90',np.percentile([r[key] for r in rows],[10,50,90]),'fit 144,256,union',*[sum(r[key]>=(b or r['bits']) for r in rows) for b in (144,256,None)])
    vals=np.array([[np.mean(r['paths'][key]) for key in ['CPM',r['now'],r['best']]] for r in rows])
    d=vals[:,2]-vals[:,1]
    print('U frozen, immediate oracle, horizon oracle',vals.mean(0),'wins',sum(d>1e-9),'gap',d.mean(),'relative %',100*d.mean()/vals[:,0].mean())
    print('strict immediate sacrifice wins',sum(r['paths'][r['now']][0]>r['paths'][r['best']][0]+1e-9 and x>1e-9 for r,x in zip(rows,d)))
    with (out/'rows.json').open('x') as dst:
        json.dump(dict(rows=rows,times=times),dst,indent=2)
if __name__=='__main__':
    lim,noise,power=single()
    with lim,noise,power:
        probe()
