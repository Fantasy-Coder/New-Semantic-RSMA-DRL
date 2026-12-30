from .align_dev import *
from scipy.stats import t as student
from time import perf_counter_ns as clock
out=a.OUT/'alpha_local'
def refine(g,st,h,var,S,p,ids,act,w):
    q=np.tile(p,(2,1));q[:,0]*=[.5,2.]
    q/=q.sum(1,keepdims=True)
    W=a.ar.beams(h,var,q,True)
    R=np.partition(a.ar.rates(S,W,a.RES),2,axis=0)[2]
    alt=a.select(g,st,'CPM',[('M',ids,R[i],i) for i in range(2)])
    if alt and alt[0]>act[0]:return alt,W[alt[2]],1
    return act,w,0

@torch.inference_mode()
def episode(g,slots,model,net,seed,arm):
    st=a.empty(g);led={};tab=None;rows=[]
    for t,(H,G,post) in enumerate(slots):
        start=clock()
        if not t:a.encode(model,g)
        x=observe(g,st,H,t);act=w=None;change=0
        if x is not None:
            h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            c,w=eval_common_cand(h,var,S);cs=[c];ws=[w];ps=[None]
            for j,z in learned_topk(net,x[None],5):
                p,ids=power(j,z,len(g))
                ci,wi=eval_pm_cand(h,var,S,p,ids,'M' if j>31 else 'P')
                cs.append((*ci[:3],len(ws)));ws.append(wi);ps.append(p)
            act=a.select(g,st,'CPM',cs)
            if act:
                ix=act[2];w=ws[ix]
                if arm and act[3][-1]=='M':act,w,change=refine(g,st,h,var,S,ps[ix],cs[ix][1],act,w)
        a.wire(g,act)
        ms=(clock()-start)/1e6
        st,led,r=a.apply(st,led,act,'CPM',w,G,t)
        if tab is None:tab=reference(g)
        scores=[a.ref.score_std_and_near15(s,d) for s,d in zip(g,st[0])]
        rows.append([g[0]['sc'],g[0]['fr'],seed,arm,t,100*utility(tab,st[0]),100*np.mean([u for u,v in scores]),100*np.mean([v for u,v in scores if v!=None]),ms if x is not None else 0,change,*[r.get(k,0) for k in ['sent_c','sent_p','eff_c','eff_p','rx_c','rx_p']]])
    return rows

def run():
    assert not (out/'rows.json').exists()
    nets=[load_net('pair_v2',i) for i in range(3)]
    model,gs=a.data()
    assert len(gs)==105 and len({g[0]['sc'] for g in gs})==21 and not set(TRAIN)&{g[0]['sc'] for g in gs}
    rows=[];rng=np.random.default_rng(123);seen=set()
    for ix in rng.permutation(len(gs)):
        g=gs[ix];slots=a.slots(g)
        if len(g) not in seen:
            for arm in range(2):episode(g,slots,model,nets[0],0,arm)
            seen.add(len(g))
        for i in range(3):
            for arm in rng.permutation(2):rows.extend(episode(g,slots,model,nets[i],i,int(arm)))
    (out/'rows.json').write_text(json.dumps(rows,default=lambda x:x.item()))
def report():
    a0=np.array(json.loads((out/'rows.json').read_text()))
    base=json.loads((a.OUT/'droo_fair/summary.json').read_text())['summary']['pair_v2_K5']['seeds']
    lines=[]
    def metrics(z):
        return [*z[:,5:8].mean(0),*np.percentile(z[z[:,8]>0,8],[50,95]),sum(z[:,9]),sum(z[:,10:12].min(1)>0),sum(z[:,14:16].min(1)>0),100*z[:,13].sum()/z[:,12:14].sum()]
    for arm in range(2):
        x=a0[a0[:,3]==arm]
        for i in [-1,0,1,2]:
            v=metrics(x if i<0 else x[x[:,2]==i])
            if arm==0 and i>=0:assert abs(v[0]-base[i]['driving'])<1e-10 and v[6]==base[i]['dual_tx']
            lines.append(f'{arm} seed{i} '+str(np.round(v,6).tolist()))
    d=np.array([np.mean(z[z[:,3]==1,5])-np.mean(z[z[:,3]==0,5]) for s in np.unique(a0[:,0]) for z in [a0[a0[:,0]==s]]])
    hw=student.ppf(.975,20)*d.std(ddof=1)/np.sqrt(21)
    lines.append(str([d.mean(),d.mean()-hw,d.mean()+hw,sum(d>1e-9),sum(d< -1e-9)]))
    print(*lines,sep='\n');(out/'report.txt').write_text('\n'.join(lines))
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        if not (out/'rows.json').exists():run()
        report()

