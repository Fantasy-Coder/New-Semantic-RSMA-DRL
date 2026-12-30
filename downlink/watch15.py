from .watch10 import *
from .step2b import power
from . import watch01 as w
from pathlib import Path
OLD=a.OUT/'watch14'
R=a.OUT/'watch15'
keys=['sent_c','sent_p','rx_c','rx_p','eff_c','eff_p']
@torch.inference_mode()
def run15(ids):
    model,_=cache('train')
    with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(TRAIN)
    nets=[]
    for i in range(3):
        d=a.OUT/'watch13'/str(i) if i else a.OUT/'watch12'
        net=Policy();net.load_state_dict(torch.load(d/f'pair{i}.pt',weights_only=True))
        nets.append([w.load('bc',i),w.load('pair',i),net.eval()])
    for sc in ids:
        path=R/f'scene{sc}.json'
        if path.exists():continue
        old={(r['fr'],r['i']):r['base'] for r in read(D/path.name) if not r['j']}
        prev={tuple(r[:5]):r[5][0] for r in read(OLD/path.name)}
        rows=[];checked=0
        for g in gs:
            if g[0]['sc']!=sc:continue
            fr=g[0]['fr'];a.encode(model,g);tab=reference(g);slots=list(draws(g,102))
            for i,agents in enumerate(nets):
                state=a.empty(g);led={}
                for t,(H,G,post) in enumerate(slots):
                    x=observe(g,state,H,t);ref=old[fr,i][t]
                    j=-1;out=[]
                    if x is not None:
                        ix,z,_,_=agents[0](x[None],greedy=True);j=ix.item()
                    for k,net in enumerate(agents[:2] if j>31 else agents[:1]):
                        s,l=copy.deepcopy((state,led));act=W=None;back=0;pc=None
                        if x is not None:
                            mu=net(x[None],j=ix,greedy=True)[1][0].numpy()
                            if not k:assert np.array_equal(mu,z[0].numpy())
                            pc=power(j,mu,len(g))[0][0]
                            if k:pc=1.
                            act,W,back,m=decide(g,s,H,post,t,0 if k else j,mu)
                            if act:assert np.isclose((abs(W)**2).sum(),a.PT)
                        s,l,st=a.apply(s,l,act,'CPM',W,G,t)
                        b=[st.get(key,0) for key in keys]
                        both=int(min(b[:2])>0);u=100*utility(tab,s[0])
                        if not k:
                            assert abs(u-ref[0])<1e-10 and [both,back,int(x is not None),*b[4:],j]==ref[3:9]
                            checked+=1;advance=(s,l)
                        if j>31:
                            pairs=[a.ref.score_std_and_near15(car,d) for car,d in zip(g,s[0])]
                            out.append([*b,both,int(min(b[2:4])>0),back,pc,u,100*np.mean([v for v,_ in pairs]),100*np.mean([v for _,v in pairs if v is not None])])
                    if out:
                        assert prev[sc,fr,i,t,j]==out[0]
                        modes=[int(net(x[None],greedy=True)[0].item()) for net in agents[1:]]
                        rows.append([sc,fr,i,t,j,out,modes])
                    state,led=advance
        assert checked==75 and len(rows)==len(prev)
        store(path,rows)

def report(ids):
    rows=sum([read(R/f'scene{s}.json') for s in ids],[])
    z=np.array([r[5] for r in rows]); assert (z[:,1,0]>0).all() and not z[:,1,1].any()
    diff=z[:,0,10:]-z[:,1,10:]
    actual=z[:,0,6]>0
    def group(m):
        if not m.any():return dict(n=0)
        y=diff[m,0]
        def split(col,values):
            return [float(diff[q,0].mean()) if (q:=m&np.array([r[col]==v for r in rows])).any() else None for v in values]
        return dict(n=len(y),delta=diff[m].mean(0).tolist(),private=z[m,0,5].mean(),win=int(sum(y>1e-10)),loss=int(sum(y< -1e-10)),seed=split(2,range(3)),scene=split(0,ids),rx_both=int(z[m,0,7].sum()))
    res={'fallback':group(~actual)}
    for i,k in enumerate(['old','new']):
        j=np.array([r[6][i] for r in rows])
        for mode,mask in [('C',j==0),('M',j>31),('P',(j>0)&(j<=31))]:
            res[k+mode]=group(mask&actual)
    print(res)
    path=R/('pilot.json' if len(ids)==1 else 'summary.json')
    if path.exists():assert read(path)==res
    else:store(path,res)
if __name__=='__main__':
    R.mkdir(exist_ok=True);ids=TRAIN[:1] if '--pilot' in sys.argv else TRAIN
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        if '--report' not in sys.argv:run15(ids)
        report(ids)
