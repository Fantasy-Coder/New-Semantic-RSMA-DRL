"""Independent OMA and NOMA policies. No changes to frozen code."""
from .joint_ablation_p1_fix import j,dv,a,qs,f2
from . import joint_ablation_p1_fix as fixed
from unittest.mock import patch
import numpy as np, torch, sys, json, time, copy, gzip
from torch import nn
D=a.OUT/'main_access'
D.mkdir(exist_ok=True)
grid=(.55,.65,.75,.85,.90,.95)
solo=[(u,u,0.) for u in range(5)]
pairs=[(u,v,p) for u in range(5) for v in range(5) if u!=v for p in grid]
labels=solo+pairs
index={k:i for i,k in enumerate(labels)}
class Policy(nn.Module):
    def __init__(self,pol):
        super().__init__()
        self.enc=j.h.head(12,24)
        self.one=j.h.head(48,1)
        self.pol=pol
        if pol=='N':
            self.two=j.h.head(73,6)
            self.i,self.k=torch.tensor([(u,v) for u,v,p in pairs[::6]]).T
    def forward(self,x):
        z=self.enc(x[:,:,:12])*x[:,:,:1]
        g=z.sum(1,keepdim=True)/x[:,:,0].sum(1)[:,None,None]
        valid=x[:,:,1]>0
        l=self.one(torch.cat((z,g.expand_as(z)),2)).squeeze(-1).masked_fill(~valid,-1e9)
        if self.pol=='OMA':return l
        i,k=self.i,self.k
        b=torch.cat((z[:,i],z[:,k],g.expand(-1,len(i),-1),x[:,i,12+k,None]),2)
        l2=self.two(b).masked_fill(~(valid[:,i]&valid[:,k])[:,:,None],-1e9)
        return torch.cat((l,l2.flatten(1)),1)

def forward(net,x,allowed_modes,j=None,z=None,greedy=False):
    l=net(x)
    p=l.softmax(1)
    if j is None:j=l.argmax(1) if greedy else torch.multinomial(p,1).flatten()
    log=l.log_softmax(1)
    net.hm=net.hz=0.
    net.hg=-(p*log).sum(1).mean()
    return j,torch.zeros((len(x),1)),log.gather(1,j[:,None]).flatten(),None

def choose(g,st,H,post,t,pol,rank=None):
    cs,W=a.fast(g,H,post,t,pol,legacy8=False)
    def key(c):
        if pol=='N':return index[c['weak'],c['strong'],float(c['alpha'])]
        assert c[0]=='P' and len(c[1])==1
        return int(c[1][0])
    if rank is not None:
        pool={key(c):c for c in cs}
        cs=[pool[i] for i in rank]
    act=a.select(g,st,pol,cs)
    if not act:return None,None,None
    c=cs[act[2]] if pol=='N' else next(c for c in cs if c[3]==act[2])
    return act,c if pol=='N' else W[act[2]],key(c)

def decide(g,state,H,post,t,i,z,variant,pol,allow):
    act,w,k=choose(g,state,H,post,t,pol,[i])
    return act,w,None,'NONE' if k is None else ('single' if k<5 else 'pair')

def train(pol):
    model,dev=dv.dev()
    gs=j.build_train_groups(model,None,pol)
    assert not {g[0]['sc'] for g in gs}&{g[0]['sc'] for g in dev}
    data=[]
    for draw in range(6):
        for g in gs:
            st,led=a.empty(g),{}
            for t,(H,G,post) in enumerate(j.draws(g,draw)):
                x=j.h.observe(g,st,H,t)
                if x is None:continue
                act,w,k=choose(g,st,H,post,t,pol)
                if act:
                    data.append((x,k))
                    st,led,_=a.apply(st,led,act,pol,w,G,t)
    X=torch.stack([x for x,k in data])
    J=torch.tensor([k for x,k in data])
    print(pol,len(J),'teacher pairs',int((J>=5).sum()),flush=True)
    torch.save((X,J),D/f'demo_{pol}.pt')
    for seed in range(6):
        dest=D/f'{pol}{seed}.json'
        if dest.exists():
            assert dv.read(dest)['hash']==dv.digest(D/f'pair_{pol}_s{seed}.pt')
            continue
        torch.manual_seed(seed)
        net=Policy(pol)
        opt=torch.optim.Adam(net.parameters(),lr=.003)
        for epoch in range(50):
            for ix in torch.randperm(len(J)).split(128):
                logits=net(X[ix])
                assert (logits.gather(1,J[ix,None])>-1e8).all()
                loss=nn.functional.cross_entropy(logits,J[ix])
                opt.zero_grad();loss.backward();opt.step()
        torch.save(net.state_dict(),D/f'bc_{pol}_s{seed}.pt')
        # The inherited trainer uses MT only for legality checks and histogram logging.
        with patch.object(j,'OUT',D),patch.object(j,'forward_masked',forward),patch.object(j,'decide_variant',decide),patch.object(j.h,'MT',torch.ones(len(labels),dtype=torch.long)):
            _,info=j.train_paired_ppo(net,gs,pol,pol,(1,),seed)
        assert len(dv.read(D/f'train_{pol}_s{seed}.json'))==24
        dv.save(dest,dict(hash=dv.digest(D/f'pair_{pol}_s{seed}.pt'),teacher=len(J),info=info))

def main():
    l,n,p=dv.single()
    with l,n,p:
        assert a.ar.phy.PT==j.EXPECTED_PT and a.ar.N==j.EXPECTED_NOISE
        assert sys.argv[1]=='train' and sys.argv[2] in ('OMA','N')
        train(sys.argv[2])

if __name__=='__main__':main()
