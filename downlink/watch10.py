"""Frozen BC; compare suffix sampling under exactly the same first action."""
from .watch01 import *
from .hppo_gae import reference,utility,decide
from .paired_ppo import trajectory
from .step2b import ROOT
from .ppo_data import read as cache
from .watch04 import store
import hashlib,time,pickle,copy
D=a.OUT/'watch10'
@torch.inference_mode()
def roll(net,g,tab,slots,first=None,seed=None):
    state=a.empty(g);ledger={};out=[]
    if seed is not None:torch.manual_seed(seed)
    for ti,(H,G,post) in enumerate(slots):
        ts=time.perf_counter_ns()
        if not ti:a.encode(model,g)
        x=observe(g,state,H,ti)
        act=w=None;back=0;m='idle';j=-1
        if x is not None:
            if ti==0 and first is not None:j,z=first
            else:
                idx,z0,_,_=net(x[None],greedy=seed is None)
                j,z=idx.item(),z0[0].numpy()
            act,w,back,m=decide(g,state,H,post,ti,j,z)
        payload=a.wire(g,act)
        ms=(time.perf_counter_ns()-ts)/1e6
        state,ledger,st=a.apply(state,ledger,act,'CPM',w,G,ti)
        if not ti:initial=copy.deepcopy(state)
        pairs=[a.ref.score_std_and_near15(s,d) for s,d in zip(g,state[0])]
        both=int(st.get('sent_c',0)>0 and st.get('sent_p',0)>0)
        assert both==int(bool(act) and m=='M')
        out.append([100*utility(tab,state[0]),100*np.mean([p[0] for p in pairs]),100*np.mean([p[1] for p in pairs if p[1]!=None]),both,back,int(x is not None),st.get('eff_c',0),st.get('eff_p',0),j,ms])
    return out,initial
@torch.inference_mode()
def run(ids):
    global model
    D.mkdir(exist_ok=True)
    with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(TRAIN)
    model,_=cache('train')
    weights=read(a.OUT/'watch04/plan.json')['weights']
    nets=[]
    for i in range(6):
        path=next(k for k in weights if k.endswith(f'bc{i}.pt'))
        assert hashlib.sha256((a.OUT/path).read_bytes()).hexdigest()==weights[path]
        net=Policy();net.load_state_dict(torch.load(a.OUT/path,weights_only=True));nets.append(net.eval())
    for sc in ids:
        dest=D/f'scene{sc}.json'
        if dest.exists():continue
        rows=[]
        for g in gs:
            if g[0]['sc']!=sc:continue
            fr=g[0]['fr'];slots=list(draws(g,102));a.encode(model,g);tab=reference(g)
            x=observe(g,a.empty(g),slots[0][0],0)
            for i,net in enumerate(nets):
                base,bs=roll(net,g,tab,slots)
                _,ref=trajectory(net,g,tab,slots,True)
                assert np.isclose(2*ref[0],np.mean([v[0] for v in base]))
                for j in range(2):
                    seed=((sc*100+fr)*6+i)*20+j*10
                    torch.manual_seed(seed)
                    first=None
                    if x is not None:
                        idx,z,_,_=net(x[None]);first=(idx.item(),z[0].numpy())
                    det,ds=roll(net,g,tab,slots,first)
                    if bs==ds:assert [v[0] for v in det]==[v[0] for v in base]
                    rnd=[]
                    for k in range(4):
                        seq,rs=roll(net,g,tab,slots,first,seed+1+k)
                        assert rs==ds and seq[0][:-1]==det[0][:-1]
                        rnd.append(seq)
                    rows.append(dict(sc=sc,fr=fr,i=i,j=j,seed=seed,same=bs==ds,base=base,det=det,rnd=rnd))
        assert len(rows)==60
        store(dest,rows);print('saved',sc,flush=True)
def report(ids):
    rows=sum([read(D/f'scene{s}.json') for s in ids],[])
    assert len(rows)==len(ids)*60
    def metric(z):
        q=z.reshape(-1,10)
        ms=z[...,1:,:].reshape(-1,10);ms=ms[ms[:,5]>0,9]
        return [*q[:,:3].mean(0),q[:,3].mean()*100,q[:,4].sum()/q[:,5].sum()*100,100*q[:,7].sum()/q[:,6:8].sum(),*np.percentile(ms,[50,95])]
    b,d,r=[np.array([v[k] for v in rows]) for k in ('base','det','rnd')]
    y=(d[:,:,0]-b[:,:,0]).mean(1);z=(r[:,:,:,0]-b[:,None,:,0]).mean(2)
    same=np.array([v['same'] for v in rows]);nz=abs(y)>1e-10
    assert not nz[same].any()
    def calc(m):
        if not m.any():return {}
        u=m&nz
        return dict(n=int(m.sum()),nonzero=int(u.sum()),mse=float(np.mean(y[m]**2)),variance=float(z[m].var(1,ddof=1).mean()),shift=float((z[m]-y[m,None]).mean()),flip=int(((np.sign(y[u,None])*z[u])< -1e-10).sum()),tie=int((abs(z[u])<=1e-10).sum()),changed=int((abs(z[m])>1e-10).sum()))
    res=dict(base=metric(b),det=metric(d),rnd=metric(r),same=calc(same),different=calc(~same),scene=[calc((~same)&np.array([v['sc']==s for v in rows])) for s in ids])
    print(res)
    path=D/('pilot.json' if len(ids)==1 else 'summary.json')
    if path.exists():assert read(path)==res
    else:store(path,res)
if __name__=='__main__':
    ids=TRAIN[:1] if '--pilot' in sys.argv else TRAIN
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        if '--report' not in sys.argv:run(ids)
        report(ids)
