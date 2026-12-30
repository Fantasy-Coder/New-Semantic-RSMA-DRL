"""Independent five-slot evaluation. No tuning or training."""
from .watch01 import *
from .watch04 import store
from .hppo_gae import decide,reference,utility
from .step2b import power
import hashlib,time
D=a.OUT/'watch09'
LEGACY=False

def reduce_group(g,state,H,post,t,j,z):
    p,u=power(j,z,len(g))
    if len(u)<2:return (*decide(g,state,H,post,t,j,z),None)
    req='M' if j>31 else 'P'
    opts=[u]+[u[:k]+u[k+1:] for k in range(len(u))]
    ps=np.tile(p,(len(opts),1))
    for ix,k in enumerate(u,1):
        ps[ix,k+1]=0
        ps[ix,1:]*=p[1:].sum()/ps[ix,1:].sum()
    h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
    W=a.ar.beams(h,var,ps,True)
    cap=np.partition(a.ar.rates(S,W,a.RES),2,axis=0)[2]
    act=a.select(g,state,'CPM',[(req,v,cap[ix],ix) for ix,v in enumerate(opts)])
    if act:
        k=act[2]
        return act,W[k],0,req,u[k-1] if k else None
    _,cap,W=a.search(h,var,S,'C',a.RES)
    return a.select(g,state,'CPM',[('C',[],cap[0],0)]),W[0],1,'C',None

@torch.inference_mode()
def evaluate(g,draws,tag,model,agent,r):
    state=a.empty(g);ledger={};out=[];pol=a.TAGS.get(tag,'CPM')
    table=None
    for t,(H,G,post) in enumerate(draws):
        removed=None;start=time.perf_counter_ns()
        if not t:a.encode(model,g)
        front=time.perf_counter_ns()
        act=beam=None;back=0;mode='idle'
        if agent is not None:
            x=observe(g,state,H,t)
            active=x is not None
            if active:
                idx,m,_,_=agent(x[None],greedy=True)
                j=idx.item()
                if tag.startswith('drop'):
                    act,beam,back,mode,removed=reduce_group(g,state,H,post,t,j,m[0].numpy())
                else:act,beam,back,mode=decide(g,state,H,post,t,j,m[0].numpy())
        else:
            active=any(o['base'][j]>o['base'][d.get(k,0)] and o['rel']>0
                for s,d in zip(g,state[0]) for k,o in s['o'].items() for j in (1,2) if j>d.get(k,0))
            if active:
                cand,W=a.fast(g,H,post,t,pol,legacy8=LEGACY)
                act=a.select(g,state,pol,cand)
                if act:
                    beam=W[act[2]] if pol=='N' else W[act[2]].copy()
                    mode='N' if pol=='N' else act[3][-1]
        payload=a.wire(g,act)
        end=time.perf_counter_ns()
        if act and pol!='N':assert np.isclose((abs(beam)**2).sum(),a.PT)
        state,ledger,st=a.apply(state,ledger,act,pol,beam,G,t)
        if table is None:table=reference(g)
        pairs=[a.ref.score_std_and_near15(s,d) for s,d in zip(g,state[0])]
        y=np.mean([p[0] for p in pairs]);near=[p[1] for p in pairs if p[1] is not None]
        if agent is None and LEGACY:assert abs(y-r['MA'][tag]['slot_mean'][t])<1e-12,(tag,t,y)
        cars=[100*utility([u],[v]) for u,v in zip(table,state[0])]
        out.append(dict(cars=cars,removed=removed,weak=int(np.argmin(np.linalg.norm(G,axis=1))),sc=r['sc'],fr=r['fr'],slot=t+1,tag=tag,active=int(active),tx=int(bool(act)),
            mode=mode if act else 'idle',fallback=back,ms=(end-start)/1e6,front=(front-start)/1e6,
            pc=float((abs(beam[:,0])**2).sum()/a.PT) if act else None,stats=st,driving=utility(table,state[0]),iou=y,near=np.mean(near) if near else None,c=st.get('eff_c',0),p=st.get('eff_p',0)))
    return out

def run(pilot):
    D.mkdir(exist_ok=True)
    model,gs=a.data()
    ids=sorted({g[0]['sc'] for g in gs})
    assert len(ids)==21 and not set(ids)&set(TRAIN)
    weights=read(a.OUT/'watch04/plan.json')['weights']
    agents={}
    for i in range(6):
        path=next(k for k in weights if k.endswith(f'pair{i}.pt'))
        assert hashlib.sha256((a.OUT/path).read_bytes()).hexdigest()==weights[path]
        net=Policy();net.load_state_dict(torch.load(a.OUT/path,weights_only=True))
        for k in ('pair','drop'):agents[k+str(i)]=net.eval()
    cases=[(g,a.slots(g)) for g in gs]
    for n in sorted(set(map(len,gs))):
        g,d=next(x for x in cases if len(x[0])==n)
        for k,v in agents.items():evaluate(g,d,k,model,v,g[0])
    for sc in ids[:5] if pilot else ids:
        dest=D/f'scene{sc}.json'
        if dest.exists():continue
        prev={(r['f'],r['i'],r['t']):r for r in read(a.OUT/'watch08'/dest.name)}
        rng=np.random.default_rng([236,sc]);rows=[]
        for rep in range(3):
            here=[x for x in cases if x[0][0]['sc']==sc]
            for ix in rng.permutation(len(here)):
                g,d=here[ix];r=g[0]
                for k in rng.permutation(list(agents)):
                    z=evaluate(g,d,k,model,agents[k],r)
                    first=True
                    for ti,v in enumerate(z):
                        v['rep']=rep
                        old=prev[r['fr'],int(k[-1]),ti]
                        both=int(v['stats'].get('sent_c',0)>0 and v['stats'].get('sent_p',0)>0)
                        assert both==(v['mode']=='M')
                        if k.startswith('pair') or first:
                            check=old['old' if k.startswith('pair') else 'new']
                            assert [100*v['driving'],100*v['iou'],100*v['near'],both,v['fallback'],v['c'],v['p'],int(v['mode']=='M')]==check,(sc,r['fr'],k,ti,v,check)
                            if k.startswith('drop'):
                                assert old['removed']==v['removed']
                                if v['removed'] is not None:first=False
                    rows.extend(z)
        assert len(rows)==900
        store(dest,rows)
        print('saved',sc,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):run('--pilot' in sys.argv)


