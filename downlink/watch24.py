from .watch15 import *
OUT=a.OUT/'watch24'
@torch.inference_mode()
def run(ids):
    model,_=cache('train')
    with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(TRAIN)
    nets=[w.load('bc',i) for i in range(3)]
    for sc in ids:
        dest=OUT/f'scene{sc}.json'
        if dest.exists():continue
        prev={tuple(r[:5]):r[5] for r in read(R/dest.name)}
        rows=[]
        for g in gs:
            if g[0]['sc']!=sc:continue
            fr=g[0]['fr'];a.encode(model,g);tab=reference(g);slots=list(draws(g,102))
            for i,net in enumerate(nets):
                state=a.empty(g);led={}
                for t,(H,G,post) in enumerate(slots):
                    x=observe(g,state,H,t)
                    if x is None:continue
                    ix,z,_,_=net(x[None],greedy=True);j=ix.item()
                    if j>31:
                        torch.manual_seed(((sc*1000+fr)*3+i)*5+t)
                        samples=[net(x[None],j=ix)[1] for _ in range(16)]
                    out=[]
                    for k,zz in enumerate([z]+(samples if j>31 else [])):
                        s,l=copy.deepcopy((state,led))
                        mu=zz[0].numpy()
                        act,W,back,m=decide(g,s,H,post,t,j,mu)
                        if act:assert np.isclose((abs(W)**2).sum(),a.PT)
                        s,l,st=a.apply(s,l,act,'CPM',W,G,t)
                        if not k:advance=s,l
                        if j>31:
                            b=[st.get(key,0) for key in keys]
                            pairs=[a.ref.score_std_and_near15(car,d) for car,d in zip(g,s[0])]
                            out.append([*b,int(min(b[:2])>0),int(min(b[2:4])>0),back,power(j,mu,len(g))[0][0],100*utility(tab,s[0]),100*np.mean([v for v,_ in pairs]),100*np.mean([v for _,v in pairs if v is not None])])
                    if out:
                        ref=prev[sc,fr,i,t,j]
                        assert out[0]==ref[0]
                        rows.append([sc,fr,i,t,j,ref[1],out])
                    state,led=advance
        assert len(rows)==len(prev)
        store(dest,rows)
def summarize(ids):
    rows=sum([read(OUT/f'scene{s}.json') for s in ids],[])
    z=np.array([r[6] for r in rows]);c=np.array([r[5][10] for r in rows])
    base=z[:,0,10]-c;sample=z[:,1:,10].mean(1)-c
    def group(mask):
        if not mask.any():return dict(n=0)
        def stats(q):
            return dict(n=len(q),both=q[:,6].sum(),rx=q[:,7].sum(),back=q[:,8].sum(),private=100*q[:,5].sum()/q[:,4:6].sum(),mean=q.mean(0).tolist())
        return dict(n=int(mask.sum()),gap=[base[mask].mean(),sample[mask].mean()],reverse=int(((base[mask]>1e-10)&(sample[mask]<-1e-10)).sum()),det=stats(z[mask,0]),rnd=stats(z[mask,1:].reshape(-1,13)))
    pos=(base>1e-10)&(z[:,0,6]>0)
    res=dict(all=group(np.ones(len(c),bool)),positive=group(pos))
    for i in range(3):res[str(i)]=group(pos&np.array([r[2]==i for r in rows]))
    for k,v in res.items():print(k,{a:b for a,b in v.items() if a not in ('det','rnd')})
    dest=OUT/('pilot.json' if len(ids)==1 else 'summary.json')
    if dest.exists():assert read(dest)==res
    else:store(dest,res)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True);ids=TRAIN[:1] if '--pilot' in sys.argv else TRAIN
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        if '--report' not in sys.argv:run(ids)
        summarize(ids)
