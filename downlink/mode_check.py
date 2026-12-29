"""Frozen-state mode-selection diagnostic only. No optimizer or blind split."""
import json,time
from unittest.mock import patch
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .hppo_pilot import Policy,OUT,observe,a,TRAIN,reference,utility
from .step2b import power

def force_pm(module,args,out):
    # Request one conditional private and one conditional mixed proposal.
    return out.new_tensor([[0.,1.,0.],[0.,0.,1.]])

def online(g,state,H,post,t,net,model):
    start=time.perf_counter_ns()
    if not t:a.encode(model,g)
    if net is None:
        cand,W=a.fast(g,H,post,t,'CPM')
        winner=a.select(g,state,'CPM',cand)
        mode=winner[3][-1]
    else:
        x=observe(g,state,H,t)
        j,z,_,_=net(x[None].expand(2,-1,-1),greedy=True)
        assert 0<j[0]<=31<j[1]
        h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
        choices=[power(i,v,len(g)) for i,v in zip([0,*j.tolist()],[None,*z.numpy()])]
        W=a.ar.beams(h,var,np.stack([p for p,_ in choices]),True)
        cap=np.partition(a.ar.rates(S,W,a.RES),2,axis=0)[2]
        cand=[(m,ids,cap[i],i) for i,(m,(_,ids)) in enumerate(zip('CPM',choices))]
        winner=a.select(g,state,'CPM',cand)
        mode=winner[3][-1]
    payload=a.wire(g,winner)
    end=time.perf_counter_ns()
    return mode,cand,W,(end-start)/1e6

@torch.inference_mode()
def main():
    model,groups=a.data()
    old=json.loads((OUT/'power_audit.json').read_text())
    assert len(groups)==105 and not set(TRAIN)&{g[0]['sc'] for g in groups}
    nets={'search':None}
    for i in range(3):
        net=Policy()
        net.load_state_dict(torch.load(OUT/f'hppo{i}.pt',weights_only=True))
        net.mode.register_forward_hook(force_pm)
        nets[str(i)]=net.eval()
    rng=np.random.default_rng(456);rows=[];warmed=set()
    for g in groups:
        a.encode(model,g)
        tab=reference(g);state=a.empty(g);led={}
        for t,(H,G,post) in enumerate(a.slots(g)):
            if observe(g,state,H,t) is None:continue
            prev=old[len(rows)]
            assert (prev['sc'],prev['fr'],prev['t'])==(g[0]['sc'],g[0]['fr'],t)
            init=utility(tab,state[0])
            row=dict(sc=prev['sc'],fr=prev['fr'],t=t)
            if len(g) not in warmed:
                for net in nets.values():online(g,state,H,post,t,net,model)
                warmed.add(len(g))
            for rep in range(3):
                for k in rng.permutation(list(nets)):
                    mode,c,W,ms=online(g,state,H,post,t,nets[k],model)
                    if rep:
                        assert row[k]['pick']==mode
                        row[k]['ms'].append(ms)
                        continue
                    acts={m:a.select(g,state,m,c) for m in 'CPM'}
                    assert acts[mode][0]==max(b[0] for b in acts.values() if b)
                    values={};pred={}
                    for m,b in acts.items():
                        if b is None:continue
                        w=W[b[2]]
                        assert np.isclose((abs(w)**2).sum(),a.PT)
                        d,ld,_=a.apply(state,led,b,'CPM',w,G,t)
                        values[m]=float(100*(utility(tab,d[0])-init))
                        pred[m]=float(b[0][0]*100/len(g))
                        if m=='C' and k=='search':next_state=(d,ld)
                    assert np.isclose(values['C'],prev['C'],atol=1e-10)
                    if k=='search':assert np.isclose(values[mode],prev['base'],atol=1e-10)
                    row[k]=dict(pick=mode,actual=values,pred=pred,ms=[ms])
            state,led=next_state
            rows.append(row)
            if len(rows)%100==0:print(len(rows),flush=True)
    assert len(rows)==509
    (OUT/'mode_check.json').write_text(json.dumps(rows,default=lambda x:x.item()))
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
