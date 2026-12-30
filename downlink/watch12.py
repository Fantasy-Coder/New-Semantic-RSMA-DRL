from .paired_ppo import *
from . import watch01 as w
import copy
OUT=a.OUT/'watch12'

@torch.no_grad()
def local(net,g,tab,slots,check):
    if check:
        with torch.random.fork_rng(devices=[]):
            orig,ret=trajectory(net,g,tab,slots,False)
    pair=(a.empty(g),{})
    samples=[];r=[];ref=[]
    def step(pair,t,greedy):
        state,led=pair
        H,G,post=slots[t]
        x=observe(g,state,H,t)
        if x is not None:
            j,z,lp,_=net(x[None],greedy=greedy)
            act,beam,_,_=decide(g,state,H,post,t,j.item(),z[0].numpy())
            state,led,_=a.apply(state,led,act,'CPM',beam,G,t)
            if not greedy:samples.append((x,j,z,lp,t))
        return (state,led),10*utility(tab,state[0])
    for t in range(len(slots)):
        with torch.random.fork_rng(devices=[]):
            q=copy.deepcopy(pair);s=[]
            for u in range(t,len(slots)):
                q,v=step(q,u,True);s.append(v)
            ref.append(np.cumsum(s[::-1])[-1])
        pair,v=step(pair,t,False);r.append(v)
    y=np.cumsum(r[::-1])[::-1]
    if check:
        assert np.array_equal(ret,y)
        for x,z in zip(orig,samples,strict=True):
            assert x[-1]==z[-1] and all(torch.equal(k,l) for k,l in zip(x[:-1],z[:-1]))
    return samples,y,ref
def train(gs,seed):
    net=load('bc',seed).train()
    torch.manual_seed(seed)
    opt=torch.optim.Adam([p for k,p in net.named_parameters() if not k.startswith('critic.')],lr=.0001)
    tabs=list(map(reference,gs));rng=np.random.default_rng(945);hist=[]
    for epoch in range(24):
        buf=[];scores=[]
        for i in rng.permutation(len(gs))[:24]:
            g=gs[i];slots=list(draws(g,epoch+10))
            _,base=trajectory(net,g,tabs[i],slots,True)
            samples,ret,ref=local(net,g,tabs[i],slots,epoch==0)
            assert base[0]==ref[0]
            scores.append([ret[0],base[0]])
            buf.extend((x,j,z,l,ret[t]-ref[t]) for x,j,z,l,t in samples)
        x,j,z,l,y=zip(*buf)
        X,J,Z,L=torch.stack(x),torch.cat(j),torch.cat(z),torch.cat(l)
        adv=torch.tensor(y,dtype=torch.float32)
        adv=(adv-adv.mean())/(adv.std()+1e-6)
        for step in range(4):
            _,_,lp,_=net(X,J,Z)
            if not step:assert torch.allclose(lp,L,atol=1e-5)
            ratio=(lp-L).exp()
            loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            loss=loss-.01*net.hm-.005*net.hg-.001*net.hz
            net.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        hist.append([epoch,(np.mean(scores,0)*2).tolist(),torch.bincount(MT[J].long(),minlength=3).tolist()])
    torch.save(net.state_dict(),OUT/f'pair{seed}.pt')
    (OUT/f'train{seed}.json').write_text(json.dumps(hist))
    print(seed,hist[-1],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        if not (OUT/'pair0.pt').exists():train(b.groups(),0)
