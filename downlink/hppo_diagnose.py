"""Counterfactuals on frozen common trajectories, development split only."""
from .hppo_pilot import *
from .step2b import power
from .step2a_kernels import lower

@torch.inference_mode()
def run():
    model,groups=a.data()
    assert len(groups)==105 and not set(TRAIN)&{g[0]['sc'] for g in groups}
    nets=[]
    for i in range(3):
        net=Policy()
        net.load_state_dict(torch.load(OUT/f'hppo{i}.pt',weights_only=True))
        nets.append(net.eval())
    torch.manual_seed(345)
    rows=[]
    for g in groups:
        a.encode(model,g)
        tab=reference(g);state=a.empty(g);led={}
        for t,(H,G,post) in enumerate(a.slots(g)):
            x=observe(g,state,H,t)
            if x is None:continue
            init=utility(tab,state[0])
            c,W=a.fast(g,H,post,t,'CPM',legacy8=True)
            def gain(act,w):
                if not act:return None
                d,_,_=a.apply(state,led,act,'CPM',w,G,t)
                return float(100*(utility(tab,d[0])-init))
            acts={k:a.select(g,state,k,c) for k in 'CPM'}
            row=dict(sc=g[0]['sc'],fr=g[0]['fr'],t=t)
            for k,b in acts.items():
                row[k]=gain(b,W[b[2]]) if b else None
            b=acts['M']
            if b:
                p=(abs(W[b[2]])**2).sum(0)/a.PT
                ids=c[b[2]][1]
                mid=31+sum(1<<i for i in ids)
                row['alpha']=float(p[0])
            h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            ps=[];names=[]
            for net in nets:
                X=x[None].expand(8,-1,-1)
                probs=net.mode((net.enc(X[:,:,:12])*X[:,:,:1]).sum(1)/3).softmax(1)[0]
                row.setdefault('prob',[]).append(probs.tolist())
                assert probs.argmax()==0
                for kind,m in [('mix',2),('priv',1)]:
                    def force(_,args,out):
                        out.fill_(-1e9);out[:,m]=0
                        return out
                    handle=net.mode.register_forward_hook(force)
                    j,z,_,_=net(X)
                    handle.remove()
                    for ji,zi in zip(j.tolist(),z.numpy()):
                        ps.append(power(ji,zi,len(g))[0]);names.append(kind)
                if b:
                    _,z,_,_=net(X,torch.full((8,),mid))
                    for zi in z.numpy():
                        q=power(mid,zi,len(g))[0]
                        ps.append(q);names.append('fixed')
                        q2=q.copy();q2[1:]*=(1-p[0])/(1-q[0]);q2[0]=p[0]
                        ps.append(q2);names.append('alpha_fixed')
            beams=a.ar.beams(h,var,np.array(ps),True)
            caps=lower(a.ar.rates(S,beams,a.RES).transpose(1,2,3,0))
            for name,p0,w,cap in zip(names,ps,beams,caps):
                cand=('M' if p0[0] else 'P',np.flatnonzero(p0[1:]).tolist(),cap,0)
                val=gain(a.select(g,state,'CPM',[cand]),w)
                row.setdefault(name,[]).append(val)
            rows.append(row)
            if acts['C']:
                state,led,_=a.apply(state,led,acts['C'],'CPM',W[acts['C'][2]],G,t)
    (OUT/'diagnosis.json').write_text(json.dumps(rows))
    print(len(rows))
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):run()
