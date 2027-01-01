"""Self-critical clipped PPO. Same reward and actor; no teacher after initialization."""
import json,sys
import numpy as np
import torch
from unittest.mock import patch
from threadpoolctl import threadpool_limits
from . import bc_hppo as b, hppo_eval as ev
from .hppo_gae import a,Policy,observe,decide,reference,utility,draws,MT
def load(tag, seed):
    net = Policy()
    net.load_state_dict(torch.load(b.OUT / f'{tag}{seed}.pt', weights_only=True))
    return net.eval()
OUT=a.OUT/'paired_ppo'

@torch.no_grad()
def trajectory(net,g,tab,slots,greedy):
    state=a.empty(g);led={};buf=[];r=[]
    for t,(H,G,post) in enumerate(slots):
        x=observe(g,state,H,t)
        if x is not None:
            j,z,lp,_=net(x[None],greedy=greedy)
            act,w,_,_=decide(g,state,H,post,t,j.item(),z[0].numpy())
            state,led,_=a.apply(state,led,act,'CPM',w,G,t)
            if not greedy:buf.append((x,j,z,lp,t))
        r.append(10*utility(tab,state[0]))
    return buf,np.cumsum(r[::-1])[::-1]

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
            samples,ret=trajectory(net,g,tabs[i],slots,False)
            scores.append([ret[0],base[0]])
            buf.extend((x,j,z,l,ret[t]-base[t]) for x,j,z,l,t in samples)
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
        if '--train' in sys.argv:
            gs=b.groups()
            for seed in range(3):train(gs,seed)
        if '--eval' in sys.argv:
            from scipy.stats import t
            from .hppo_gae import Policy,TRAIN
            model,gs=a.data()
            assert len(gs)==105 and not set(TRAIN)&{g[0]['sc'] for g in gs}
            cases=[(g,a.slots(g),r) for g,r in zip(gs,a.reference_rows(),strict=True)]
            old=json.loads((b.OUT/'round0.json').read_text())
            rows={};result={};scenes={}
            def digest(z):
                assert len(z)==525
                return np.array([[100*np.mean([r[k] for r in z if r['sc']==sc and r[k]!=None]) for k in ('driving','iou','near')] for sc in sorted({r['sc'] for r in z})])
            with patch.multiple(ev,observe=observe,LEGACY=False):
                for seed in range(3):
                    tag=f'pair{seed}'
                    agent=Policy()
                    agent.load_state_dict(torch.load(OUT/f'{tag}.pt',weights_only=True))
                    agent.eval()
                    z=[r for g,d,ref in cases for r in ev.evaluate(g,d,tag,model,agent,ref)]
                    rows[tag]=z
                    key=lambda z:{(r['sc'],r['fr'],r['slot']) for r in z}
                    assert key(z)==key(old[f'bc{seed}'])
                    scenes[tag]=digest(z)
                    def total(k):return int(sum(r['stats'].get(k,0) for r in z))
                    result[tag]=dict(score=scenes[tag].mean(0).tolist(),modes=[sum(r['mode']==m for r in z) for m in ['C','P','M','idle']],both=sum(r['stats'].get('sent_c',0)>0 and r['stats'].get('sent_p',0)>0 for r in z),fallback=sum(r['fallback'] for r in z),private=100*total('eff_p')/(total('eff_p')+total('eff_c')))
                    print(tag,result[tag],flush=True)
            for base in ['bc','ft','RSMA','hppo']:
                raw=np.stack([scenes[f'pair{i}']-digest(old[base if base=='RSMA' else base+str(i)]) for i in range(3)])
                d=raw.mean(0);m=d.mean(0);half=t.ppf(.975,20)*d.std(0,ddof=1)/np.sqrt(21)
                result[base]=[m.tolist(),(m-half).tolist(),(m+half).tolist(),(d>0).sum(0).tolist(),raw.mean(1).tolist()]
                print(base,result[base][:4])
            (OUT/'deploy.json').write_text(json.dumps(rows,default=lambda v:v.item()))
            (OUT/'summary.json').write_text(json.dumps(result,indent=2))
