"""Paired training-only diagnosis of stochastic vs deterministic BC rollouts."""
import json
import numpy as np
import torch
from unittest.mock import patch
from threadpoolctl import threadpool_limits
from . import bc_hppo as b
from .hppo_gae import a,Policy,MT,observe,decide,utility,reference,draws
OUT=a.OUT/'bc_probe'
def load(tag,seed):
    net=Policy()
    net.load_state_dict(torch.load(b.OUT/f'{tag}{seed}.pt',weights_only=True))
    return net.eval()

@torch.inference_mode()
def rollout(net,g,tab,slots,kind):
    state=a.empty(g);led={};values=[];counts=np.zeros(6,int)
    for t,(H,G,post) in enumerate(slots):
        x=observe(g,state,H,t)
        if x is not None:
            x=x[None]
            j,mu,_,_=net(x,greedy=True)
            k,z,_,_=net(x)
            if kind=='power':
                z=mu+(z-net(x,k,greedy=True)[1]);k=j
            if kind=='discrete':z=net(x,k,greedy=True)[1]
            if kind=='greedy':k,z=j,mu
            counts[0]+=int(k.item()!=j.item())
            counts[1]+=int(MT[k].item()!=MT[j].item())
            counts[2]+=1
            act,w,back,m=decide(g,state,H,post,t,k.item(),z[0].numpy())
            counts[3]+=back;counts[4]+=int(m=='M')
            state,led,st=a.apply(state,led,act,'CPM',w,G,t)
            counts[5]+=int(bool(st.get('eff_p',0)))
        values.append(100*utility(tab,state[0]))
    return [np.mean(values),*counts.tolist()]

def main():
    OUT.mkdir(exist_ok=True)
    gs=b.groups();tabs=list(map(reference,gs))
    data={}
    for seed in range(3):
        net=load('bc',seed);ft=load('ft',seed)
        rows=[]
        for i,(g,tab) in enumerate(zip(gs,tabs)):
            slots=list(draws(g,101))
            row={}
            for kind in ('greedy','power','discrete','all','ft'):
                torch.manual_seed(1000*seed+i)
                row[kind]=rollout(ft if kind=='ft' else net,g,tab,slots,'greedy' if kind=='ft' else kind)
            rows.append(row)
        data[seed]=rows
        for k in rows[0]:
            z=np.array([r[k] for r in rows])
            print(seed,k,round(z[:,0].mean(),4),z[:,1:].sum(0),flush=True)
        print('std',np.std([r['all'][0] for r in rows]),np.std([r['all'][0]-r['greedy'][0] for r in rows]),flush=True)
    (OUT/'probe.json').write_text(json.dumps(data))

if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
