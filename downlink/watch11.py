from .watch10 import *
OUT=a.OUT/'watch11'

@torch.inference_mode()
def replay(net,g,tab,slots,row):
    def step(pair,t,action=None):
        state,led=pair
        H,G,post=slots[t]
        x=observe(g,state,H,t)
        j=-1;act=w=None;back=0
        if x is not None:
            if action is None:
                ix,z,_,_=net(x[None],greedy=True)
                action=(ix.item(),z[0].numpy())
            j,z=action
            act,w,back,_=decide(g,state,H,post,t,j,z)
        s,l,st=a.apply(state,led,act,'CPM',w,G,t)
        return (s,l),10*utility(tab,s[0]),[int(st.get('sent_c',0)>0 and st.get('sent_p',0)>0),back,int(x is not None),st.get('eff_c',0),st.get('eff_p',0),j]
    p=(a.empty(g),{});b=copy.deepcopy(p)
    vals=[];ever=False
    for t in range(5):
        if t<2:torch.manual_seed(row['seed']+t)
        x=observe(g,p[0],slots[t][0],t)
        act=None
        if x is not None:
            ix,z,_,_=net(x[None])
            act=(ix.item(),z[0].numpy())
        diff=p[0]!=b[0]
        alt=None
        if diff and act is not None:
            q=copy.deepcopy(p);alt=0.
            with torch.random.fork_rng(devices=[]):
                for u in range(t,5):
                    q,v,_=step(q,u);alt+=v
        with torch.random.fork_rng(devices=[]):
            b,bv,bs=step(b,t)
        p,pv,ps=step(p,t,act)
        for rec,v,st in [(row['base'][t],bv,bs),(row['rnd'][0][t],pv,ps)]:
            assert abs(rec[0]-10*v)<1e-10 and rec[3:9]==st
        vals.append((pv,bv,alt,ever,diff,ps))
        ever|=p[0]!=b[0]
    out=[]
    for t,(_,_,alt,prior,diff,ps) in enumerate(vals):
        if not ps[2]:continue
        ret=sum(v[0] for v in vals[t:])
        old=ret-sum(v[1] for v in vals[t:])
        new=ret-alt if diff else old
        assert prior or abs(old-new)<1e-10
        out.append([row['sc'],row['fr'],row['i'],row['j'],t,prior,diff,old,new,ps[0]])
    return out

def stats(x):
    o,n=x[:,7:9].T
    return dict(count=len(x),old=float(np.mean(o**2)),new=float(np.mean(n**2)),delta2=float(np.mean((o-n)**2)),flip=int(((np.sign(o)*n < -1e-10)&(abs(o)>1e-10)).sum()),flat=int(((abs(n)<=1e-10)&(abs(o)>1e-10)).sum()),revive=int(((abs(o)<=1e-10)&(abs(n)>1e-10)).sum()))
def main(ids):
    OUT.mkdir(exist_ok=True)
    if '--report' not in sys.argv:
        with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
        assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(TRAIN)
        model,_=cache('train');groups={}
        for g in gs:
            if g[0]['sc'] in ids:
                a.encode(model,g);groups[g[0]['sc'],g[0]['fr']]=(g,reference(g),list(draws(g,102)))
        weights=read(a.OUT/'watch04/plan.json')['weights'];nets=[]
        for i in range(6):
            path=next(k for k in weights if k.endswith(f'bc{i}.pt'))
            assert hashlib.sha256((a.OUT/path).read_bytes()).hexdigest()==weights[path]
            net=Policy();net.load_state_dict(torch.load(a.OUT/path,weights_only=True));nets.append(net.eval())
        for sc in ids:
            dest=OUT/f'scene{sc}.json'
            if dest.exists():continue
            data=[]
            for r in read(D/dest.name):
                data.extend(replay(nets[r['i']],*groups[sc,r['fr']],r))
            store(dest,data);print('saved',sc,flush=True)
    x=np.array(sum([read(OUT/f'scene{s}.json') for s in ids],[]))
    y=x[x[:,6]==1]
    scenes=[stats(y[y[:,0]==s]) for s in ids]
    res=dict(total=len(x),before=int(sum(x[:,5]==0)),rejoined=int(sum(x[:,5]>x[:,6])),lower=sum(s['new']<s['old'] for s in scenes),all_changed=stats(y),mixed=stats(y[y[:,9]==1]),scenes=scenes,seeds=[stats(y[y[:,2]==i]) for i in range(6)])
    print({k:v for k,v in res.items() if k not in ('scenes','seeds')})
    path=OUT/('pilot.json' if len(ids)==1 else 'summary.json')
    if path.exists():assert read(path)==res
    else:store(path,res)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        main(TRAIN[:1] if '--pilot' in sys.argv else TRAIN)
