"""Frozen-state power audit. No training, no evaluation-set selection."""
from .hppo_pilot import *
from .step2a_kernels import lower
from scipy.special import expit,ndtr


def grid(h,var,S,subsets,alphas):
    p=np.zeros((len(alphas)*len(subsets),1+len(h)))
    p[:,0]=np.tile(alphas,len(subsets))
    ids=[u for u in subsets for _ in alphas]
    for i,u in enumerate(ids):
        p[i,np.add(u,1)]=(1-p[i,0])/len(u)
    w=a.ar.beams(h,var,p,True)
    cap=lower(a.ar.rates(S,w,a.RES).transpose(1,2,3,0))
    return [('M',u,cap[i],i) for i,u in enumerate(ids)],w

@torch.inference_mode()
def run():
    old=json.loads((OUT/'diagnosis.json').read_text())
    model,groups=a.data()
    assert len(groups)==105 and not set(TRAIN)&{g[0]['sc'] for g in groups}
    nets=[]
    for i in range(3):
        net=Policy()
        net.load_state_dict(torch.load(OUT/f'hppo{i}.pt',weights_only=True))
        nets.append(net.eval())
    rng=np.random.default_rng(2026)
    rows=[]
    for g in groups:
        a.encode(model,g)
        tab=reference(g);state=a.empty(g);led={}
        for t,(H,G,post) in enumerate(a.slots(g)):
            x=observe(g,state,H,t)
            if x is None:continue
            init=utility(tab,state[0])
            c,W=a.fast(g,H,post,t,'CPM',legacy8=True)
            h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            n=(1<<len(g))-1
            cut=1+4*n
            assert len(c)==cut+8*n
            cs,ws=a.fast(g,H,post,t,'CPM')
            assert len(cs)==cut and np.allclose(ws,W[:cut],rtol=1e-10,atol=1e-13)
            assert all(d[:2]==e[:2] and np.allclose(d[2],e[2]) for d,e in zip(cs,c[:cut],strict=True))
            def gain(act,w):
                if not act:return None
                d,_,_=a.apply(state,led,act,'CPM',w,G,t)
                return float(100*(utility(tab,d[0])-init))
            def pick(cs,w,pol='CPM'):
                b=a.select(g,state,pol,cs)
                return b,gain(b,w[b[2]]) if b else None
            bc,C=pick(c,W,'C')
            bm,M=pick(c,W,'M')
            full,F=pick(c,W)
            base,B=pick(c[:cut],W)
            row=dict(sc=g[0]['sc'],fr=g[0]['fr'],t=t,C=C,M=M,original=F,base=B,
                     extra=full[2]>=cut,mode=full[3][-1],base_mode=base[3][-1])
            prev=old[len(rows)]
            for key in ('sc','fr','t','C','M'):assert row[key]==prev[key]
            assert C is not None
            subsets=[v[1] for v in c[cut::8]]
            for key,al in [('uniform8',np.arange(1,9)/9),('symmetric8',np.sin(np.pi*(np.arange(8)+.5)/16)**2)]:
                other,w=grid(h,var,S,subsets,al)
                z,val=pick(other,w)
                row[key]=val if z and z[0]>base[0] else B
            # Keep original online-selected mixed subset and equal private shares across laws.
            # If no mixed action packs, use the first eligible singleton.
            u=c[bm[2]][1] if bm else [int(torch.where(x[:,1]>0)[0][0])]
            mid=torch.tensor([31+sum(1<<i for i in u)])
            mu=np.repeat([net(x[None],mid,greedy=True)[1][0,0].item() for net in nets],8)
            z=rng.standard_normal(24);v=ndtr(z)
            alphas=dict(frozen=expit(mu+.45*z),narrow=expit(.45*z),
                        broad=expit(np.pi/np.sqrt(3)*z),uniform=v,beta_half=np.sin(np.pi*v/2)**2)
            cand,w=grid(h,var,S,[u],np.r_[np.arange(1,100)/100,np.concatenate(list(alphas.values()))])
            _,row['dense']=pick(cand[:99],w)
            orders=a.ref.build_orders_v2(g,*state,(1,2),'nofb_rel')
            with patch.object(a.ref,'build_orders_v2',lambda *args:orders):
                for i,key in enumerate(alphas):
                    opts=cand[99+i*24:99+(i+1)*24]
                    vals=[pick([o],w)[1] for o in opts]
                    _,best=pick(opts,w)
                    row[key]=[vals,best]
            rows.append(row)
            state,led,_=a.apply(state,led,bc,'CPM',W[bc[2]],G,t)
            if len(rows)%100==0:print(len(rows),flush=True)
    assert len(rows)==len(old)==509
    (OUT/'power_audit.json').write_text(json.dumps(rows,default=lambda x:x.item()))
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):run()
