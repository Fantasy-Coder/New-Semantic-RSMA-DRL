"""No legacy teacher, no blind split. Matched conditional HPPO architecture."""
import json,pickle,sys
from unittest.mock import patch
import torch
import numpy as np
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from . import hppo_gae as h, hppo_eval as ev
from .hppo_gae import a,Policy,MT,mask,observe,reference,draws
from .step2b import power
OUT=a.OUT/'bc_hppo'
def groups():
    with (h.ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(h.TRAIN)
    model,_=a.data()
    for g in gs:a.encode(model,g)
    return gs

def teacher(gs):
    rows=[]
    for draw in range(6):
        for g in gs:
            state=a.empty(g);led={}
            for t,(H,G,post) in enumerate(draws(g,draw)):
                x=observe(g,state,H,t)
                if x is None:continue
                cand,W=a.fast(g,H,post,t,'CPM',legacy8=False)
                act=a.select(g,state,'CPM',cand)
                if not act:continue
                w=W[act[2]]
                p=(abs(w)**2).sum(0)/a.PT
                ids=np.flatnonzero(p[1:]>0)
                j=sum(1<<int(k) for k in ids)+(31 if len(ids) and p[0]>0 else 0)
                z=np.zeros(6,np.float32)
                if j>31:z[0]=np.log(p[0]/p[1:].sum())
                if len(ids):
                    v=np.log(p[1+ids]);z[1+ids]=v-v.mean()
                assert all(x[k,1]>0 for k in ids) and np.allclose(power(j,z,len(g))[0],p,atol=1e-7)
                rows.append((x,j,z))
                state,led,_=a.apply(state,led,act,'CPM',w,G,t)
        print('draw',draw,len(rows),flush=True)
    X,J,Z=zip(*rows)
    demo=torch.stack(X),torch.tensor(J),torch.from_numpy(np.stack(Z))
    print('teacher',torch.bincount(MT[demo[1]].long()),flush=True)
    torch.save(demo,OUT/'demo.pt')

if __name__=='__main__' and '--teacher' in sys.argv:
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):teacher(groups())
    sys.exit()

def clone(net,seed):
    X,J,Z=torch.load(OUT/'demo.pt',weights_only=True)
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    # Retrieve pre-mask logits without changing the policy.
    logits={}
    def save(name):
        def hook(module,args,out):logits[name]=out
        return hook
    handles=[getattr(net,k).register_forward_hook(save(k)) for k in ('mode','group')]
    for epoch in range(50):
        for ix in torch.randperm(len(J)).split(128):
            x,j,z=X[ix],J[ix],Z[ix]
            _,mu,_,_=net(x,j,greedy=True)
            lg=logits['group'].squeeze(2).masked_fill((x[:,:,1]<=0).float()@h.U.T>0,-1e9)
            mode=F.cross_entropy(logits['mode'],MT[j].long())
            subset=(F.cross_entropy(lg,(j-1)%31,reduction='none')*(j!=0)).mean()
            reg=(F.smooth_l1_loss(mu,z,reduction='none')*mask(j)).sum()/len(j)
            loss=mode+subset+.35*reg
            opt.zero_grad();loss.backward();opt.step()
    for handle in handles:handle.remove()
    torch.save(net.state_dict(),OUT/f'bc{seed}.pt')
    with torch.no_grad():
        pred=net(X,greedy=True)[0]
        print('BC',seed,'train modes',torch.bincount(MT[pred].long(),minlength=3),'match',float((MT[pred]==MT[J]).float().mean()),flush=True)

def train(gs,seed):
    torch.manual_seed(seed);net=Policy();clone(net,seed)
    tabs=list(map(reference,gs))
    rng=np.random.default_rng(945)
    warm=torch.optim.Adam(net.critic.parameters(),lr=.003)
    opt=torch.optim.Adam([dict(params=[p for k,p in net.named_parameters() if not k.startswith('critic.')],lr=.0001),
                          dict(params=net.critic.parameters(),lr=.003)])
    hist=[]
    for epoch in range(-4,24):
        if epoch==0:
            frozen=torch.load(OUT/f'bc{seed}.pt',weights_only=True)
            assert all(torch.equal(p,frozen[k]) for k,p in net.named_parameters() if not k.startswith('critic.'))
        buf=[];scores=[]
        order=rng if epoch>=0 else np.random.default_rng(400+epoch)
        for i in order.permutation(len(gs))[:24]:
            rows,y=h.episode(net,gs[i],tabs[i],epoch+10)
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
            loss=.5*F.mse_loss(val,Y)
            if epoch>=0:
                ratio=(lp-L).exp()
                loss=loss-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                loss=loss-.01*net.hm-.005*net.hg-.001*net.hz
            net.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            (warm if epoch<0 else opt).step()
        hist.append([epoch,float(np.mean(scores)),torch.bincount(MT[J].long(),minlength=3).tolist()])
    print('PPO',seed,hist[-1],flush=True)
    torch.save(net.state_dict(),OUT/f'ft{seed}.pt')
    (OUT/f'train{seed}.json').write_text(json.dumps(hist))

if __name__=='__main__' and '--train' in sys.argv:
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        gs=groups()
        for seed in range(3):train(gs,seed)
    sys.exit()

def evaluate():
    from scipy.stats import t
    model,gs=a.data()
    assert len(gs)==105 and not set(h.TRAIN)&{g[0]['sc'] for g in gs}
    cases=[(g,a.slots(g),r) for g,r in zip(gs,a.reference_rows(),strict=True)]
    agents={'RSMA':None}
    for k in ('bc','ft','hppo'):
        for i in range(3):
            net=Policy()
            net.load_state_dict(torch.load((h.OUT if k=='hppo' else OUT)/f'{k}{i}.pt',weights_only=True))
            agents[k+str(i)]=net.eval()
    for n in sorted(set(map(len,gs))):
        g,d,r=next(q for q in cases if len(q[0])==n)
        for tag,net in agents.items():ev.evaluate(g,d,tag,model,net,r)
    rng=np.random.default_rng(236);rows={k:[] for k in agents}
    for rep in range(3):
        for i in rng.permutation(len(cases)):
            g,d,r=cases[i]
            for k in rng.permutation(list(agents)):
                rows[k].extend(ev.evaluate(g,d,k,model,agents[k],r))
        print('timed',rep,flush=True)
        (OUT/f'round{rep}.json').write_text(json.dumps({k:v[-525:] for k,v in rows.items()},default=lambda x:x.item()))
    result={};scenes={}
    for tag,z in rows.items():
        def sig(data):return {(r['sc'],r['fr'],r['slot']):(r['mode'],r['driving'],r['iou'],r['stats']) for r in data}
        first=z[:525]
        assert len(z)==1575 and sig(first)==sig(z[525:1050])==sig(z[1050:])
        scenes[tag]=np.array([[100*np.mean([r[k] for r in first if r['sc']==sc]) for k in ('driving','iou')] for sc in sorted({r['sc'] for r in first})])
        def total(k):return int(sum(r['stats'].get(k,0) for r in first))
        def share(k):return 100*total(k+'_c')/(total(k+'_c')+total(k+'_p'))
        result[tag]=dict(score=scenes[tag].mean(0).tolist(),near=100*np.mean([r['near'] for r in first if r['near'] is not None]),
          active=np.percentile([r['ms'] for r in z if r['active']],[50,95]).tolist(),
          modes=[sum(r['mode']==m for r in first) for m in ['C','P','M','idle']],fallback=sum(r['fallback'] for r in first),
          power=100*np.mean([r['pc'] for r in first if r['tx']]),sent=share('sent'),eff=share('eff'),
          same=total('cross_same'),diff=total('cross_diff'),both=sum(r['stats'].get('sent_c',0)>0 and r['stats'].get('sent_p',0)>0 for r in first))
        print(tag,result[tag])
    for k,b in [('ft','bc'),('ft','hppo'),('bc','hppo'),('ft','RSMA'),('bc','RSMA')]:
        d=np.mean([scenes[k+str(i)]-scenes[b if b=='RSMA' else b+str(i)] for i in range(3)],0)
        m=d.mean(0);half=t.ppf(.975,20)*d.std(0,ddof=1)/np.sqrt(21)
        result[k+'-'+b]=[m.tolist(),(m-half).tolist(),(m+half).tolist(),(d>0).sum(0).tolist()]
        print(k,b,result[k+'-'+b])
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__' and '--eval' in sys.argv:
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):
        evaluate()
