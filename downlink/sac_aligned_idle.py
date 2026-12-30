"""Counterfactual at unsent active SAC steps. Never used in decisions."""
from .sac_aligned_eval import *
from unittest.mock import patch
from collections import Counter

@torch.inference_mode()
def check():
    _,gs,model=inputs()
    saved=read(OUT/'rows.json')
    result=[]
    orig=a.select
    for name in ['v1','v2','aligned']:
        for seed in range(3):
            net=Actor(hid=64)
            net.load_state_dict(torch.load(OUT/f'{name}_{seed}.pt',weights_only=True))
            net.eval()
            for g in gs:
                slots=a.slots(g)
                a.encode(model,g);tab=reference(g)
                sc=g[0]['sc']
                data=[r for r in saved[name] if r[0]==sc and r[2]==seed]
                def select(group,st,pol,cs):
                    act=orig(group,st,pol,cs)
                    if act is not None:return act
                    # All three SAC runs had 105 active slots per seed.
                    t=next(it)
                    mode,ids,cap,_=cs[0]
                    orders=a.ref.build_orders_v2(g,*st,(1,2),'nofb_rel')
                    empty=any(not orders[u+1] for u in ids)
                    H,G,post=slots[t]
                    h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
                    c,w=eval_common_cand(h,var,S)
                    alt=orig(g,st,pol,[c])
                    after,_,r=a.apply(st,{(u,k,j):[] for u,parts in enumerate(st[1]) for k,j in parts},alt,pol,w,G,t)
                    result.append(dict(name=name,seed=seed,sc=sc,t=t,mode=mode,empty=empty,
                                      sent=r.get('sent_c',0),gain=float(100*(utility(tab,after[0])-utility(tab,st[0])))))
                    return act
                it=iter([r[4] for r in data if r[8] and not (r[10] or r[11])])
                with patch.object(a,'select',select):
                    rows=episode(g,slots,model,name,net,seed,1,0)
                assert next(it,None) is None
                for r,d in zip(rows,data,strict=True):
                    assert r[:8]+r[9:]==d[:8]+d[9:]
        x=[r for r in result if r['name']==name]
        print(name,len(x),sum(r['empty'] for r in x),sum(r['sent']>0 for r in x),sum(r['gain']>1e-9 for r in x),Counter(r['t'] for r in x))
    with (OUT/'idle.json').open('x') as f:json.dump(result,f)
if __name__=='__main__':
    l,n,p=single()
    with l,n,p:check()

