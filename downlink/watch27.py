from .watch10 import *
R=a.OUT/'watch27'
def policy(path):
    n=Policy();n.load_state_dict(torch.load(path,weights_only=True));return n.eval()
@torch.inference_mode()
def build():
    model,_=cache('train')
    with (ROOT/'tmp_2b_groups').open('rb') as f:gs=pickle.load(f)
    assert len(gs)==35 and {g[0]['sc'] for g in gs}==set(TRAIN)
    weights=read(a.OUT/'watch04/plan.json')['weights']
    nets=[]
    for i in range(6):
        path=next(k for k in weights if k.endswith(f'bc{i}.pt'))
        assert hashlib.sha256((a.OUT/path).read_bytes()).hexdigest()==weights[path]
        nets.append(policy(a.OUT/path))
    rows=[];checked=0
    for sc in TRAIN:
        old={(r['fr'],r['i']):r['base'] for r in read(D/f'scene{sc}.json') if not r['j']}
        for g in gs:
            if g[0]['sc']!=sc:continue
            fr=g[0]['fr'];a.encode(model,g);tab=reference(g);slots=list(draws(g,102))
            for i,net in enumerate(nets):
                state=a.empty(g);led={}
                for t,(H,G,post) in enumerate(slots):
                    x=observe(g,state,H,t);ref=old[fr,i][t]
                    j=-1;act=W=None;back=0
                    if x is not None:
                        ix,z,_,_=net(x[None],greedy=True);j=ix.item()
                        rows.append([sc,fr,i,t,j,x.tolist()])
                        act,W,back,_=decide(g,state,H,post,t,j,z[0].numpy())
                    state,led,st=a.apply(state,led,act,'CPM',W,G,t)
                    both=int(min(st.get('sent_'+k,0) for k in 'cp')>0)
                    assert abs(100*utility(tab,state[0])-ref[0])<1e-10
                    assert [both,back,int(x is not None),st.get('eff_c',0),st.get('eff_p',0),j]==ref[3:9]
                    checked+=1
    assert checked==1050
    store(R/'states.json',rows)
@torch.inference_mode()
def run(i,rows):
    weights=read(a.OUT/'watch04/plan.json')['weights']
    path=next(k for k in weights if k.endswith(f'bc{i}.pt'))
    d=a.OUT/'watch12' if i==0 else a.OUT/('watch13' if i<3 else 'watch26')/str(i)
    x=torch.tensor([r[5] for r in rows],dtype=torch.float32)
    def probs(n):
        y=[]
        with n.mode.register_forward_hook(lambda m,x,z:y.append(z)):
            ix=n(x,greedy=True)[0]
        assert torch.equal(MT[ix].long(),y[0].argmax(1))
        return y[0].double().log_softmax(1)
    p,q=probs(policy(a.OUT/path)),probs(policy(d/f'pair{i}.pt'))
    own=np.array([r[2]==i for r in rows])
    assert np.array_equal(p.argmax(1).numpy()[own],MT[torch.tensor([r[4] for r in rows])].numpy()[own])
    store(R/f'seed{i}.json',torch.stack([p,q],1).tolist())
def summary(i,rows):
    v=np.array(read(R/f'seed{i}.json'));p,q=v[:,0],v[:,1]
    kl=((p-q)*np.exp(p)).sum(1);assert kl.min()>-1e-10
    b,c=p.argmax(1),q.argmax(1);conf=np.exp(p.max(1))
    def stat(m):
        if not m.any():return None
        return dict(n=int(m.sum()),kl=kl[m].mean(),pm=np.exp(p[m,2]).mean(),qm=np.exp(q[m,2]).mean(),switch=int(sum(b[m]!=c[m])),table=np.bincount(3*b[m]+c[m],minlength=9).reshape(3,3).tolist())
    return dict(all=stat(conf>0),own=stat(np.array([r[2]==i for r in rows])),bins=[stat(m) for m in [conf<.5,(conf>=.5)&(conf<.8),conf>=.8]],scenes=[stat(np.array([r[0]==s for r in rows])) for s in TRAIN])
if __name__=='__main__':
    R.mkdir(exist_ok=True);torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        if not (R/'states.json').exists() and '--report' not in sys.argv:build()
        rows=read(R/'states.json');res=[]
        for i in range(1 if '--pilot' in sys.argv else 6):
            if not (R/f'seed{i}.json').exists() and '--report' not in sys.argv:run(i,rows)
            s=summary(i,rows);res.append(s);print(i,s['all'])
        dest=R/('pilot.json' if len(res)==1 else 'summary.json')
        if dest.exists():assert read(dest)==res
        else:store(dest,res)
