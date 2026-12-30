from .watch15 import *
DEST=a.OUT/'watch16'

@torch.inference_mode()
def run16(ids):
    model,_=cache('train')
    with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(TRAIN)
    nets=[w.load('bc',i) for i in range(3)]
    for sc in ids:
        path=DEST/f'scene{sc}.json'
        if path.exists():continue
        prev={tuple(r[:5]):r for r in read(R/path.name)}
        old={(r['fr'],r['i']):r['base'] for r in read(D/path.name) if not r['j']}
        rows=[]
        for g in gs:
            if g[0]['sc']!=sc:continue
            fr=g[0]['fr'];a.encode(model,g);tab=reference(g);slots=list(draws(g,102))
            for i,net in enumerate(nets):
                def step(pair,t,common=False):
                    s,l=pair;H,G,post=slots[t];x=observe(g,s,H,t)
                    act=W=None;j=-1;back=0
                    if x is not None:
                        ix,z,_,_=net(x[None],greedy=True);j=0 if common else ix.item()
                        act,W,back,m=decide(g,s,H,post,t,j,z[0].numpy())
                        if act:assert np.isclose((abs(W)**2).sum(),a.PT)
                    s,l,st=a.apply(s,l,act,'CPM',W,G,t)
                    b=[st.get(k,0) for k in keys]
                    p=[a.ref.score_std_and_near15(car,d) for car,d in zip(g,s[0])]
                    v=[100*utility(tab,s[0]),100*np.mean([u for u,_ in p]),100*np.mean([v for _,v in p if v is not None])]
                    return (s,l),[*v,*b,int(min(b[:2])>0),int(min(b[2:4])>0),back,j]
                pair=(a.empty(g),{});base=[];pre=[]
                for t in range(5):
                    pre.append(copy.deepcopy(pair));pair,v=step(pair,t);base.append(v)
                    ref=old[fr,i][t]
                    assert np.allclose(v[:3],ref[:3],rtol=0,atol=1e-10) and [v[9],v[11],*v[7:9],v[12]]==[ref[3],ref[4],*ref[6:9]]
                for t,v in enumerate(base):
                    if v[-1]<=31:continue
                    r=prev[sc,fr,i,t,v[-1]]
                    alt=base[:t];pair=pre[t]
                    for u in range(t,5):
                        pair,z=step(pair,u,u==t);alt.append(z)
                    for arm,ref in zip([base,alt],r[5]):
                        assert arm[t][3:12]==ref[:9] and arm[t][:3]==ref[10:]
                    if not v[9]:assert np.array_equal(np.array(base)[:,:11],np.array(alt)[:,:11])
                    rows.append([*r[:5],r[6],base,alt])
        assert len(rows)==len(prev)
        store(path,rows)
def summarize(ids):
    rows=sum([read(DEST/f'scene{s}.json') for s in ids],[])
    a0,b0=[np.array([r[k] for r in rows]) for k in (6,7)]
    t=np.array([r[3] for r in rows]);idx=np.arange(len(rows))
    good=a0[idx,t,9]>0
    delta=a0[:,:,:3]-b0[:,:,:3];now=delta[idx,t,0];y=delta.mean(1)
    def group(m):
        if not m.any():return {}
        def sub(q):
            return [int(q.sum()),float(y[q,0].mean()),int(((now[q]>1e-10)&(y[q,0]<-1e-10)).sum()),int(((now[q]<-1e-10)&(y[q,0]>1e-10)).sum())] if q.any() else None
        return dict(total=sub(m),delta=y[m].mean(0).tolist(),last=delta[m,-1].mean(0).tolist(),wins=int(sum(y[m,0]>1e-10)),loss=int(sum(y[m,0]<-1e-10)),slot=[sub(m&(t==u)) for u in range(5)],seed=[sub(m&np.array([r[2]==i for r in rows])) for i in range(3)],scene=[sub(m&np.array([r[0]==i for r in rows])) for i in ids])
    res={'fallback':group(~good)}
    for i,k in enumerate(['old','new']):
        j=np.array([r[5][i] for r in rows])
        for name,mask in [('C',j==0),('M',j>31),('P',(j>0)&(j<=31))]:
            res[k+name]=group(good&mask)
            print(k+name,{u:v for u,v in res[k+name].items() if u not in ['scene','slot']})
    dest=DEST/('pilot.json' if len(ids)==1 else 'summary.json')
    if dest.exists():assert read(dest)==res
    else:store(dest,res)
if __name__=='__main__':
    DEST.mkdir(exist_ok=True);ids=TRAIN[:1] if '--pilot' in sys.argv else TRAIN
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        if '--report' not in sys.argv:run16(ids)
        summarize(ids)
