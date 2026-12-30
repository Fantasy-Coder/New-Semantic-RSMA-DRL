from .watch10 import *
from .step2b import power
from . import watch01 as w
from pathlib import Path
R=a.OUT/'watch14'
keys=['sent_c','sent_p','rx_c','rx_p','eff_c','eff_p']
@torch.inference_mode()
def run14(ids):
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
                    for k,net in enumerate(agents if j>31 else agents[:1]):
                        s,l=copy.deepcopy((state,led));act=W=None;back=0;pc=None
                        if x is not None:
                            mu=net(x[None],j=ix,greedy=True)[1][0].numpy()
                            if not k:assert np.array_equal(mu,z[0].numpy())
                            pc=power(j,mu,len(g))[0][0]
                            act,W,back,m=decide(g,s,H,post,t,j,mu)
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
                    if out:rows.append([sc,fr,i,t,j,out])
                    state,led=advance
        assert checked==75
        store(path,rows)
def report14(ids):
    rows=sum([read(R/f'scene{s}.json') for s in ids],[])
    z=np.array([r[-1] for r in rows])
    def count(c):
        return [z[[r[c]==i for r in rows],:,5].sum(0).tolist() for i in sorted({r[c] for r in rows})]
    res=dict(n=len(rows),totals=z[:,:,:9].sum(0).tolist(),means=z[:,:,9:].mean(0).tolist(),seed=count(2),scene=count(0))
    print(res)
    dest=R/('pilot.json' if len(ids)==1 else 'summary.json')
    if dest.exists():assert read(dest)==res
    else:store(dest,res)
if __name__=='__main__':
    R.mkdir(exist_ok=True)
    ids=TRAIN[:1] if '--pilot' in sys.argv else TRAIN
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        if '--report' not in sys.argv:run14(ids)
        report14(ids)
