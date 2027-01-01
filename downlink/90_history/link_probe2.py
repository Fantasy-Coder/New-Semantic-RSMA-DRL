from .dev6 import a,dev,single,network,paths
from .qos_screen import requests
from . import qos_lexico_dev as q
from .driving_objective import reference,utility
from unittest.mock import patch
from statistics import NormalDist
from collections import Counter
import numpy as np,json,torch
OUT=a.OUT/'fast2'
def sparse(x):
    z=np.sort(x)[::-1]
    th=(z.cumsum()-1)/np.arange(1,len(x)+1)
    return np.maximum(x-th[z>th][-1],0)

def explore(g,slot,sc):
    H,G,post=slot
    h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,0)))
    tab=reference(g)
    def test(p):
        ids=np.flatnonzero(p[1:]).tolist()
        if not ids:c,w=q.eval_common_cand(h,var,S)
        else:c,w=q.eval_pm_cand(h,var,S,p,ids,'M' if p[0]>0 else 'P')
        st=a.empty(g)
        act=a.select(g,st,'CPM',[c])
        if not act:return 0.,False,False
        after,_,r=a.apply(st,{},act,'CPM',w,G,0)
        return float(100*utility(tab,after[0])),bool(r['sent_c'] and r['sent_p']),bool(r['rx_c'] and r['rx_p'])
    base=test(np.eye(len(g)+1)[0])[0]
    rows=[]
    for x in np.random.default_rng([73,sc]).normal(size=(32,len(g)+1)):
        for key,p in [('soft',np.exp(x)/np.exp(x).sum()),('sparse',sparse(x))]:
            assert np.isclose(p.sum(),1)
            u,tx,rx=test(p)
            rows.append([sc,key,p.tolist(),base,u,tx,rx])
    return rows

@torch.inference_mode()
def run():
    model,gs=dev()
    orig=a.apply
    jobs=[(k,k,network(p),i,5,1) for k,i,p in paths() if k=='pair_v2']
    rows=[];probe=[]
    for g in gs:
        if g[0]['fr']!=50:continue
        sc=g[0]['sc']
        slots=a.slots(g)
        a.encode(model,g)
        req=requests(g)[0]
        probe.extend(explore(g,slots[0],sc))
        def hook(st,led,act,pol,w,G,t):
            if act:
                pk=act[1];c=pk[0][0]
                rates=a.ar.rates(G[None],w[None],a.RES)[0,0]
                private={items[0][0]:size for size,items,common in pk if not common and size}
                users={it[0] for size,items,common in pk for it in items}
                n=len(private)+len(users)*int(c>0)
                if n:
                    z=NormalDist().inv_cdf(1-1e-5/n)
                    f=np.maximum(0,rates-z*np.sqrt(144*(1-2**(-2*rates/144)))/np.log(2))
                    for u in sorted(users):
                        for j,b in enumerate([c,private.get(u,0)]):
                            if not b:continue
                            def state(r):
                                return 'sic' if j and c>r[u,0] else 'short' if b>r[u,j] else 'ok'
                            rows.append([sc,job[3],t,u,j,b,float(rates[u,j]),float(f[u,j]),state(rates),state(f)])
            return orig(st,led,act,pol,w,G,t)
        for job in jobs:
            with patch.object(a,'apply',hook):q.trace_arm_lex(g,slots,model,job,req,'lexico_s5')
    for j in range(2):
        r=[x for x in rows if x[4]==j]
        print(j,len(r),Counter(x[-2] for x in r),Counter(x[-1] for x in r),np.median([x[6]-x[7] for x in r]))
    for k in ['soft','sparse']:
        r=[x for x in probe if x[1]==k]
        print(k,len(r),sum(x[-2] for x in r),sum(x[-1] for x in r),sum(x[-1] and x[4]>x[3]+1e-10 for x in r),np.mean([x[4]-x[3] for x in r]))
    with (OUT/'link.json').open('x') as f:json.dump(dict(link=rows,probe=probe),f)
if __name__=='__main__':
    l,n,p=single()
    with l,n,p:run()
