"""Matched-budget curriculum. No teacher, new rewards or deployment constraints."""
import sys,json,pickle
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from . import hppo_gae as h, hppo_eval as ev
from .hppo_gae import a, Policy, MT
OUT=a.OUT/'hppo_curriculum'

class Gate:
    # Forced episodes use a point mass in BOTH sampling and PPO replay.
    forced=None
    def __call__(self,module,args,out):
        if self.forced is None:return out
        m=torch.as_tensor(self.forced).expand(len(out)).long()
        return torch.full_like(out,-1e9).scatter_(1,m[:,None],0.)

@torch.no_grad()
def probe(net,gate,gs,tabs):
    results={}
    for mode in (0,1,2,None):
        gate.forced=mode
        vals=[];counts=np.zeros(5,int)
        for g,tab in zip(gs,tabs):
            state=a.empty(g); ledger={}
            for t,(H,G,post) in enumerate(h.draws(g,100)):
                x=h.observe(g,state,H,t)
                if x is not None:
                    j,z,_,_=net(x[None],greedy=True)
                    act,w,back,_=h.decide(g,state,H,post,t,j.item(),z[0].numpy())
                    counts[int(MT[j.item()])]+=1
                    state,ledger,st=a.apply(state,ledger,act,'CPM',w,G,t)
                    counts[3]+=back
                    counts[4]+=int(st.get('sent_c',0)>0 and st.get('sent_p',0)>0)
                vals.append(100*h.utility(tab,state[0]))
        results[str(mode)]=[float(np.mean(vals)),counts.tolist()]
    return results

def train(seed):
    with (h.ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(h.TRAIN)
    tabs=list(map(h.reference,gs))
    torch.manual_seed(seed)
    rng=np.random.default_rng(945)
    net=Policy();gate=Gate();handle=net.mode.register_forward_hook(gate)
    opt=torch.optim.Adam([dict(params=[p for k,p in net.named_parameters() if not k.startswith('critic.')],lr=.001),
                          dict(params=net.critic.parameters(),lr=.003)])
    hist=[];checks={}
    for epoch in range(24):
        if epoch in (0,12):
            checks[epoch]=probe(net,gate,gs,tabs)
            print(seed,epoch,checks[epoch],flush=True)
        buf=[];scores=[]
        for ix,i in enumerate(rng.permutation(len(gs))[:24]):
            gate.forced=1+ix%2 if epoch<12 else None
            rows,y=h.episode(net,gs[i],tabs[i],epoch+10)
            buf.extend(rows);scores.append(y)
        x,j,z,l,y=zip(*buf)
        X,J,Z,L=torch.stack(x),torch.cat(j),torch.cat(z),torch.cat(l)
        gate.forced=MT[J] if epoch<12 else None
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
            loss=loss-.01*net.hm-.005*net.hg-.001*net.hz
            opt.zero_grad();loss.backward()
            if epoch<12:assert all(p.grad is None for p in net.mode.parameters())
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        hist.append([float(np.mean(scores)),torch.bincount(MT[J].long(),minlength=3).tolist(),net.hm.item()])
        if epoch%6==5:print(seed,epoch+1,hist[-1],flush=True)
    checks[24]=probe(net,gate,gs,tabs)
    print(seed,24,checks[24],flush=True)
    handle.remove()
    torch.save(net.state_dict(),OUT/f'hppo{seed}.pt')
    (OUT/f'train{seed}.json').write_text(json.dumps(dict(history=hist,probe=checks),indent=2))

if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        for arg in sys.argv[1:]:
            if arg=='--eval':
                with patch.multiple(ev,Policy=Policy,observe=h.observe,OUT=OUT,RESULT=OUT,LEGACY=False):ev.main()
            else:train(int(arg))
