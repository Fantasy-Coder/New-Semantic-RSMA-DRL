"""One fixed BC + hybrid PPO protocol. No test or validation split access."""
import json,pickle,collections,sys
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from . import step2a as a
from .step2b_data import draws,ROOT,TRAIN

from .driving_objective import reference, utility
OUT=a.OUT/'step2b_driving'
# Common, private subsets, mixed subsets. Only 63 support labels, no radio plans.
USE=np.array([[(i>>j)&1 for j in range(5)] for i in [0]+list(range(1,32))*2],np.float32)
MODE=np.array([0]+[1]*31+[2]*31)
UT=torch.from_numpy(USE)
MT=torch.from_numpy(MODE)
COUNT=UT.sum(1).long()
STD=torch.tensor([.45]+[.28]*5)
def features(g,state,H,t):
    n=len(g); X=np.zeros((5,12),np.float32)
    norms=np.linalg.norm(H,axis=1)
    h=H/norms[:,None]
    corr=abs(h@h.conj().T);np.fill_diagonal(corr,0)
    sets=[]
    for i,s in enumerate(g):
        d=state[0][i];p=state[1][i];keys=set();total=bits=box=best=left=0.
        for k,o in s['o'].items():
            old=d.get(k,0);y=o['base'];rel=o['rel']
            if old>=2 or rel<=0:continue
            b=(y[1]-y[old])*rel if old==0 else 0.
            z=(y[2]-y[old])*rel
            if max(b,z)<=0:continue
            keys.add(k);total+=max(b,z);box+=max(b,0);best=max(best,b,z)
            j=1 if b>=z else 2
            bits+=o['c'][j]+48-p.get((k,j),0)
            left+=p.get((k,j),0)
        sets.append(keys)
        X[i,:10]=[1,len(keys)/10,total*8,box*8,best*25,bits/4000,left/500,
                   (10*np.log10(a.PT*norms[i]**2/a.NOISE)-40)/20,corr[i].max(),corr[i].mean()]
    if not any(sets):return None
    seen=collections.Counter(k for ks in sets for k in ks)
    for i,ks in enumerate(sets):
        X[i,10]=sum(seen[k]>1 for k in ks)/max(len(ks),1)
        X[i,11]=t/4
    return torch.from_numpy(X)

class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(12,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh())
        self.global_head=nn.Sequential(nn.Linear(32,32),nn.Tanh(),nn.Linear(32,10))
        self.local=nn.Linear(32,3)
        self.value=nn.Sequential(nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x):
        f=self.enc(x)*x[:,:,:1]
        pooled=f.sum(1)/3
        z=self.global_head(pooled)
        u=self.local(f)
        logits=z[:,:3][:,MT]+z[:,3:9][:,COUNT]
        logits=logits+torch.where(MT==1,u[:,:,0]@UT.T,u[:,:,1]@UT.T)
        logits=logits.masked_fill((x[:,:,1]<=0).float()@UT.T>0,-1e9)
        return logits,torch.cat([z[:,9:],u[:,:,2]],1),self.value(pooled.detach()).flatten()

def mask(j):
    return torch.cat([(MT[j]==2)[:,None],UT[j]*(COUNT[j]>1)[:,None]],1)
def logprob(logits,mu,j,z):
    return F.log_softmax(logits,-1).gather(1,j[:,None]).flatten()-.5*((((z-mu)/STD)**2)*mask(j)).sum(1)

def teacher(gs):
    with (ROOT/'tmp_2b_teacher').open('rb') as f:demo=pickle.load(f)
    X=[];J=[];Z=[]
    for i,state,H,t,p in demo:
        x=features(gs[i],state,H,t)
        ids=np.flatnonzero(p[1:]>0)
        j=sum(1<<int(k) for k in ids)+(31 if len(ids) and p[0]>0 else 0)
        z=np.zeros(6,np.float32)
        if j>31:z[0]=np.log(p[0]/p[1:].sum())
        if len(ids):
            v=np.log(p[1+ids]);z[1+ids]=v-v.mean()
        assert x is not None and all(x[k,1]>0 for k in ids)
        X.append(x);J.append(j);Z.append(z)
    print('teacher modes',np.bincount(MODE[J]),flush=True)
    return torch.stack(X),torch.tensor(J),torch.from_numpy(np.stack(Z))

def behavior(agent,demo):
    X,J,Z=demo; opt=torch.optim.Adam(agent.parameters(),lr=.003)
    for _ in range(50):
        for ix in torch.randperm(len(J)).split(128):
            l,m,_=agent(X[ix]);j=J[ix]
            loss=F.cross_entropy(l,j)+.35*(F.smooth_l1_loss(m,Z[ix],reduction='none')*mask(j)).sum()/len(ix)
            opt.zero_grad();loss.backward();opt.step()

def power(j,z,n):
    ids=np.flatnonzero(USE[j,:n]).tolist()
    p=np.zeros(n+1)
    if not ids:p[0]=1
    else:
        if j>31:p[0]=1/(1+np.exp(-float(z[0])))
        v=z[np.add(ids,1)].astype(float)
        w=np.exp(v-v.max())
        p[np.add(ids,1)]=(1-p[0])*w/w.sum()
    return p,ids

def decide(g,state,H,post,t,j,z):
    h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
    p,ids=power(j,z,len(g))
    # Single predicted action. A single common-only feasibility fallback, no comparison.
    for back in range(2):
        if not ids:
            desc,cap,W=a.search(h,var,S,'C',a.RES)
            mode='C'
        else:
            W=a.ar.beams(h,var,p[None],True)
            R=a.ar.rates(S,W,a.RES)
            cap=np.partition(R,2,axis=0)[2]
            mode='M' if j>31 else 'P'
        act=a.select(g,state,'CPM',[(mode,ids,cap[0],0)],)
        if act or not ids:return act,W[0],back,mode
        ids=[]

@torch.no_grad()
def sample(agent,x):
    logits,mu,_=agent(x[None])
    j=torch.multinomial(logits.softmax(-1),1).flatten()
    z=mu+STD*torch.randn_like(mu)
    return int(j.item()),z[0].numpy()

def rollout(agent,g,index):
    state=a.empty(g);ledger={};rows=[];rewards=[]
    table=reference(g)
    for t,(H,G,post) in enumerate(draws(g,index)):
        x=features(g,state,H,t)
        if x is not None:
            j,z=sample(agent,x)
            act,w,_,_=decide(g,state,H,post,t,j,z)
            state,ledger,_=a.apply(state,ledger,act,'CPM',w,G,t)
            rows.append((x,j,z,t))
        y=utility(table,state[0])
        rewards.append(y*10)
    # gamma=1; zero local gain and fixed scale leave the five-slot objective unchanged.
    return [(x,j,z,sum(rewards[t:])) for x,j,z,t in rows],np.mean(rewards)/10

def finetune(agent,gs,seed):
    opt=torch.optim.Adam([{'params':[p for k,p in agent.named_parameters() if not k.startswith('value.')],'lr':.00025},
                          {'params':agent.value.parameters(),'lr':.003}])
    rng=np.random.default_rng(945)
    history=[]
    for epoch in range(16):
        buf=[];scores=[]
        for i in rng.permutation(len(gs))[:24]:
            rows,q=rollout(agent,gs[i],epoch+10)
            buf.extend(rows);scores.append(q)
        x,j,z,y=zip(*buf)
        X=torch.stack(x);J=torch.tensor(j);Z=torch.from_numpy(np.array(z));Y=torch.tensor(y,dtype=torch.float32)
        with torch.no_grad():
            l,m,v=agent(X);old=logprob(l,m,J,Z)
            adv=Y-v;adv=(adv-adv.mean())/(adv.std()+1e-6)
        for _ in range(4):
            l,m,v=agent(X)
            ratio=(logprob(l,m,J,Z)-old).exp()
            loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*F.mse_loss(v,Y)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(agent.parameters(),1.);opt.step()
        history.append(float(np.mean(scores)))
    return history

def train():
    OUT.mkdir(exist_ok=True)
    with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    demo=teacher(gs)
    for seed in range(3):
        torch.manual_seed(seed);agent=Agent()
        behavior(agent,demo)
        torch.save(agent.state_dict(),OUT/f'bc{seed}.pt')
        history=finetune(agent,gs,seed)
        torch.save(agent.state_dict(),OUT/f'ppo{seed}.pt')
        (OUT/f'train{seed}.json').write_text(json.dumps(history))
        print('finished',seed,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):train()
