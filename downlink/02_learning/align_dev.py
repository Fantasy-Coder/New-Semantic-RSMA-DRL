"""Read-only replay on existing pair_v2 K5 paths. Run python -B -m downlink.align_dev."""
from .droo_fair_audit import a,load_net,observe,power,eval_common_cand,eval_pm_cand,learned_topk,reference,utility,TRAIN
from unittest.mock import patch
from threadpoolctl import threadpool_limits
import torch,numpy as np,json,collections
D=a.OUT/'align_dev'
def inputs(g,state,x):
    orders=a.ref.build_orders_v2(g,*state,(1,2),'nofb_rel')[1:]
    first=[]; allkeys=collections.Counter()
    for order in orders:
        chosen={}
        for key,_ in order:
            chosen.setdefault(key[0],key)
            allkeys[key]+=1
        first.append(list(chosen.values()))
    cnt=collections.Counter(k for ls in first for k in ls)
    rows=[]
    for i,ls in enumerate(first):
        if not ls:continue
        n=len(ls); pool={key[0] for key,_ in orders[i] if allkeys[key]>1}
        ids=sum(any(key[0]==z[0] for j,l in enumerate(first) if i!=j for z in l) for key in ls)
        assert abs(ids/n-x[i,10].item())<1e-6
        rows.append([n,ids,len(pool),sum(cnt[z]>1 for z in ls),round(4000*x[i,5].item()),sum(z[2]+a.ref.HEADER for z in ls)])
    return rows
@torch.inference_mode()
def run():
    nets=[load_net('pair_v2',i) for i in range(3)]
    model,gs=a.data()
    assert len(gs)==105 and len({g[0]['sc'] for g in gs})==21 and not set(TRAIN)&{g[0]['sc'] for g in gs}
    D.mkdir(exist_ok=False); rows=[]
    for g in gs:
        a.encode(model,g);tab=reference(g);paths=[(a.empty(g),{}) for _ in nets]
        for t,(H,G,post) in enumerate(a.slots(g)):
            h,v,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            cand,W=a.fast(g,H,post,t,'CPM',legacy8=False)
            for i,net in enumerate(nets):
                st,led=paths[i];x=observe(g,st,H,t)
                r=dict(sc=g[0]['sc'],fr=g[0]['fr'],n=len(g),t=t+1,i=i,car=[],y=100*utility(tab,st[0]))
                rows.append(r)
                if x is None:continue
                r['car']=inputs(g,st,x)
                c,w=eval_common_cand(h,v,S);cc=[c];ww=[w]
                for j,z in learned_topk(net,x[None],5):
                    p,ids=power(j,z,len(g))
                    ci,wi=eval_pm_cand(h,v,S,p,ids,'M' if j>31 else 'P')
                    cc.append((*ci[:3],len(ww)));ww.append(wi)
                for k,cs,ws in [('net',cc,ww),('math',cand,W)]:
                    act=a.select(g,st,'CPM',cs)
                    ns,nl,stats=a.apply(st,led,act,'CPM',ws[act[2]],G,t)
                    r[k]=[act[3][-1],100*utility(tab,ns[0]),100*act[0][0]/len(g),int(min(stats['sent_c'],stats['sent_p'])>0)]
                    if k=='net':paths[i]=ns,nl;r['y']=r[k][1]
        if len(rows)%225==0: print(len(rows),flush=True)
    ref=json.loads((a.OUT/'droo_fair/summary.json').read_text())['summary']['pair_v2_K5']['seeds']
    for i in range(3):
        v=[r for r in rows if r['i']==i]
        assert abs(np.mean([r['y'] for r in v])-ref[i]['driving'])<1e-10
        assert sum(r['net'][3] for r in v if r['car'])==ref[i]['dual_tx']
    (D/'rows.json').write_text(json.dumps(rows,default=lambda x:x.item()))
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):run()
