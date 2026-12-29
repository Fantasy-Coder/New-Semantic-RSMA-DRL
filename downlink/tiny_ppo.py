"""python -B -m downlink.tiny_ppo SEED"""
import sys
import torch
from torch import nn
from .fast import np,codes,decide,read,seq,channel,threadpool_limits,Path
from .joint_screen import score
from .final_probe import step
from .evaluate import POL
OUT=Path(__file__).parent/'ppo_results'
ALL=codes(5,'CPM')
@torch.no_grad()
def features(group,state,H,err,t):
    done,parts=state
    n=len(group)
    h=H/np.linalg.norm(H,axis=1,keepdims=True)
    sim=np.abs(h@h.conj().T)-np.eye(n)
    users=np.zeros((5,6),np.float32)
    for i,s in enumerate(group):
        gains=[]
        for k,o in s['o'].items():
            old=done[i].get(k,0)
            g=max(o['ET'][old:])-o['ET'][old]
            if g>0:gains.append(g)
        users[i]=[len(gains)/10,sum(gains)*5,max(gains,default=0)*10,sum(parts[i].values())/1000,
                  (np.log10(np.linalg.norm(H[i]))+4),sim[i].max()]
    corr=np.zeros((5,5));corr[:n,:n]=sim
    x=np.r_[users.ravel(),corr.ravel(),10*err,t/4,n/5].astype('f')
    valid=users[:,0]>0
    mask=np.all(~USE|valid,axis=1)
    return torch.from_numpy(x),torch.from_numpy(mask)
USE=np.array([[i in ids for i in range(5)] for _,ids,_ in ALL])
def net(m):return nn.Sequential(nn.Linear(58,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,m))
class Policy:
    def __init__(self):
        self.actor=net(len(ALL));self.critic=net(1)
        self.calls=self.fallback=0
        self.collect=False
    @torch.no_grad()
    def __call__(self,g,state,H,err,t,pol):
        x,mask=features(g,state,H,err,t)
        logits=self.actor(x).masked_fill(~mask,-1e9)
        if self.collect:
            dist=torch.distributions.Categorical(logits=logits)
            j=dist.sample()
            self.row=(x,mask,j,dist.log_prob(j),self.critic(x).item())
        else:j=logits.argmax()
        self.calls+=1
        act=decide(g,state,H,err,pol,[ALL[int(j)]])
        if act is None and int(j)!=0:
            self.fallback+=1
            act=decide(g,state,H,err,pol,[ALL[0]])
        return act
    def rollout(self,g,slots,err):
        state=([{} for _ in g],[{} for _ in g])
        rows=[];rewards=[]
        for t,(H,G) in enumerate(slots):
            if any(max(o['ET'][d.get(k,0):])>o['ET'][d.get(k,0)] for s,d in zip(g,state[0]) for k,o in s['o'].items()):
                act=self(g,state,H,err,t,'CPM')
                if self.collect:rows.append(self.row)
                if act:
                    _,p,V,flags=act
                    a=abs(G@V)**2
                    priv=a[:,1:].sum(1);sig=a[:,1:].diagonal()
                    N=180000*10**(-19.7)
                    true=144*np.log2(1+np.stack([a[:,0]/(N+priv),sig/(N+np.maximum(0,priv-sig))],1))
                    state=step(state,(None,p,true,flags),True)
            rewards.append(np.mean([score(s,ch) for s,ch in zip(g,state[0])]))
        returns=np.cumsum(rewards[::-1])[::-1]
        return np.mean(rewards),[(*row,float(ret)) for row,ret in zip(rows,returns)]
def train(seed):
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    _,trainset=read('train');_,val=read('val')
    policy=Policy()
    a,c=policy.actor,policy.critic
    opt=torch.optim.Adam([*a.parameters(),*c.parameters()],lr=.001)
    best=-1
    history=[]
    for epoch in range(1,33):
        policy.collect=True
        buf=[]
        for it in range(64):
            g=trainset[rng.integers(len(trainset))]
            err=.1*(it%2)
            buf.extend(policy.rollout(g,channel(g,err,rng),err)[1])
        xs,ms,js,old,v,y=zip(*buf)
        x,m,j,lp=map(torch.stack,(xs,ms,js,old))
        target=torch.tensor(y,dtype=torch.float32)
        adv=target-torch.tensor(v)
        adv=(adv-adv.mean())/(adv.std()+1e-7)
        for _ in range(4):
            for idx in torch.randperm(len(buf)).split(64):
                dist=torch.distributions.Categorical(logits=a(x[idx]).masked_fill(~m[idx],-1e9))
                r=(dist.log_prob(j[idx])-lp[idx]).exp()
                loss=-torch.minimum(r*adv[idx],r.clamp(.8,1.2)*adv[idx]).mean()-.01*dist.entropy().mean()+.5*((c(x[idx]).flatten()-target[idx])**2).mean()
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_([*a.parameters(),*c.parameters()],.5)
                opt.step()
        if epoch%4==0:
            policy.collect=False
            val_iou=np.mean([policy.rollout(g,seq(g,err),err)[0] for g in val for err in [0,.1]])
            history.append([epoch,val_iou])
            print(seed,epoch,val_iou,flush=True)
            if val_iou>best:
                torch.save(dict(actor=a.state_dict(),epoch=epoch),OUT/f'{seed}.pt')
                best=val_iou
    np.savetxt(OUT/f'val{seed}.csv',history,delimiter=',',header='epoch,IoU')
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):train(int(sys.argv[1]))

