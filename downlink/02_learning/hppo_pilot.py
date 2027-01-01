"""Small, scratch-only conditional PPO. No teacher or blind data."""
import json,pickle
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from threadpoolctl import threadpool_limits
from .step2b import a,ROOT,TRAIN,features,decide,mask,STD,UT,MT,draws
from .driving_objective import reference,utility

OUT=a.OUT/'hppo_pilot'
U=UT[1:32]
def observe(g,state,H,t):
    x=features(g,state,H,t)
    if x is None:return
    h=H/np.linalg.norm(H,axis=1,keepdims=True)
    c=np.abs(h@h.conj().T)
    np.fill_diagonal(c,0)
    return torch.cat([x,torch.tensor(np.pad(c,((0,5-len(g)),)*2),dtype=torch.float32)],1)

def head(n,m):
    return nn.Sequential(nn.Linear(n,32),nn.Tanh(),nn.Linear(32,m))

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=head(12,24)
        self.mode=head(24,3)
        self.group=head(24+3+2,1)
        self.alpha=head(24+24+3+2,1)
        self.private=head(24+24+3+1,1)
        self.critic=head(24,1)

    def forward(self,x,j=None,z=None,greedy=False):
        f=self.enc(x[:,:,:12])*x[:,:,:1]
        pooled=f.sum(1)/3
        def pick(l):
            return l.argmax(1) if greedy else torch.multinomial(l.softmax(1),1).flatten()
        lm=self.mode(pooled)
        m=pick(lm) if j is None else MT[j].long()
        mode=F.one_hot(m,3).float()
        count=U.sum(1)
        groups=(U@f)/count[:,None]
        corr=x[:,:,12:]
        pair=((U@corr)*U).sum(2)/(count*(count-1)).clamp_min(1)
        extra=torch.stack([count.expand_as(pair)/5,pair],2)
        lg=self.group(torch.cat([groups,mode[:,None].expand(-1,31,-1),extra],2)).squeeze(2)
        lg=lg.masked_fill((x[:,:,1]<=0).float()@U.T>0,-1e9)
        if j is None:
            j=torch.where(m==0,0,1+pick(lg)+31*(m==2))
        b=torch.arange(len(x));q=(j-1)%31
        assert (lg[b,q][m!=0]>-1e8).all()
        chosen=torch.cat([groups[b,q],mode],1)
        alpha=self.alpha(torch.cat([pooled,chosen,extra[b,q]],1))
        link=(corr@UT[j,:,None])/count[q,None,None]
        v=self.private(torch.cat([f,chosen[:,None].expand(-1,5,-1),link],2)).squeeze(2)
        mu=torch.cat([alpha,v],1)
        if z is None:z=mu if greedy else mu+STD*torch.randn_like(mu)
        lp=lm.log_softmax(1)[b,m]+(m!=0)*lg.log_softmax(1)[b,q]
        lp=lp-.5*((((z-mu)/STD)**2)*mask(j)).sum(1)
        return j,z,lp,self.critic(pooled.detach()).flatten()

@torch.no_grad()
def episode(net,g,tab,index):
    state=a.empty(g);ledger={};rows=[];rewards=[]
    for t,(H,G,post) in enumerate(draws(g,index)):
        x=observe(g,state,H,t)
        if x is not None:
            j,z,lp,_=net(x[None])
            act,w,_,_=decide(g,state,H,post,t,j.item(),z[0].numpy())
            state,ledger,_=a.apply(state,ledger,act,'CPM',w,G,t)
            rows.append((x,j,z,lp,t))
        rewards.append(10*utility(tab,state[0]))
    return [(x,j,z,l,sum(rewards[t:])) for x,j,z,l,t in rows],np.mean(rewards)/10

def train():
    OUT.mkdir(exist_ok=True)
    with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(TRAIN)
    tabs=list(map(reference,gs))
    for seed in range(3):
        torch.manual_seed(seed)
        rng=np.random.default_rng(945)
        net=Policy()
        opt=torch.optim.Adam([dict(params=[p for k,p in net.named_parameters() if not k.startswith('critic.')],lr=.001),
                              dict(params=net.critic.parameters(),lr=.003)])
        hist=[]
        for epoch in range(24):
            buf=[];scores=[]
            for i in rng.permutation(len(gs))[:24]:
                rows,y=episode(net,gs[i],tabs[i],epoch+10)
                buf.extend(rows);scores.append(y)
            x,j,z,l,y=zip(*buf)
            X,J,Z,L=torch.stack(x),torch.cat(j),torch.cat(z),torch.cat(l)
            Y=torch.tensor(y,dtype=torch.float32)
            with torch.no_grad():
                _,_,lp,val=net(X,J,Z)
                assert torch.allclose(lp,L,atol=1e-5)
                adv=Y-val
                adv=(adv-adv.mean())/(adv.std()+1e-6)
            for _ in range(4):
                _,_,lp,val=net(X,J,Z)
                ratio=(lp-L).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*F.mse_loss(val,Y)
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            hist.append([float(np.mean(scores)),torch.bincount(MT[J].long(),minlength=3).tolist()])
            if epoch%6==5:print(seed,epoch+1,hist[-1],flush=True)
        torch.save(net.state_dict(),OUT/f'hppo{seed}.pt')
        (OUT/f'train{seed}.json').write_text(json.dumps(hist))

if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):train()

