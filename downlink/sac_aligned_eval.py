"""Same orig decision clock and scoring path for every method."""
from .alpha_fair import *
from .sac_aligned import inputs,OUT,v1,Actor,action_to_power_v2,encode_obs_np,obs_fn
from .dev6 import single,paths,network,digest,read,D
from scipy.stats import t as student
import json
@torch.inference_mode()
def episode(g,slots,model,kind,net,seed,K,arm):
    st=a.empty(g);led={};tab=None;rows=[]
    for t,(H,G,post) in enumerate(slots):
        start=clock()
        if not t:a.encode(model,g)
        active=any(o['base'][j]>o['base'][d.get(k,0)] and o['rel']>0 for s,d in zip(g,st[0]) for k,o in s['o'].items() for j in (1,2) if j>d.get(k,0))
        act=w=None;change=0
        if active and kind=='RSMA':
            cs,ws=a.fast(g,H,post,t,'CPM',legacy8=False)
            act=a.select(g,st,'CPM',cs)
            if act:w=ws[act[2]].copy()
        elif active and kind in ('v1','v2','aligned'):
            x=obs_fn(g,st,H,t)
            o,m=encode_obs_np(x,len(g))
            z,_=net.sample(torch.from_numpy(o)[None],torch.from_numpy(m)[None],greedy=True)
            fn=v1.action_to_power if kind=='v1' else action_to_power_v2
            p,ids,mode=fn(z[0].numpy(),len(g))
            h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            c,w=eval_common_cand(h,var,S) if not ids else eval_pm_cand(h,var,S,p,ids,mode)
            act=a.select(g,st,'CPM',[c])
        elif active:
            h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            c,w=eval_common_cand(h,var,S);cs=[c];ws=[w];ps=[None]
            if net is not None:
                x=observe(g,st,H,t)
                props=[(*power(j,z,len(g)),'M' if j>31 else 'P') for j,z in learned_topk(net,x[None],K)]
            else:props=heuristic_topk(g,st,H,K) if kind=='heur95' else []
            for p,ids,m in props:
                ci,wi=eval_pm_cand(h,var,S,p,ids,m)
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
        rows.append([g[0]['sc'],g[0]['fr'],seed,arm,t,100*utility(tab,st[0]),100*np.mean([u for u,v in scores]),100*np.mean([v for u,v in scores if v!=None]),ms if active else 0,change,*[r.get(k,0) for k in ['sent_c','sent_p','eff_c','eff_p','rx_c','rx_p']],len(g)])
    return rows

def summarize(rs):
    z=np.array(rs,float)
    priv=100*z[:,13].sum()/max(1,z[:,12:14].sum())
    m=z[z[:,8]>0,8]
    return dict(mean=z[:,5:8].mean(0).tolist(),last=z[z[:,4]==4,5:8].mean(0).tolist(),
                dual=int((z[:,10:12]>0).all(1).sum()),rx=int((z[:,14:16]>0).all(1).sum()),
                slots=len(rs),private=priv,ms=np.percentile(m,[50,95]).tolist(),active=len(m))

def run():
    _,groups,model=inputs()
    jobs=[(k,None,-1,1,0) for k in ['Common','RSMA']]
    for k,i,p in paths():
        if k=='pair_v2' and i<3:
            assert digest(p)==read(D/'manifest.json')['weights'][p.relative_to(a.OUT).as_posix()]
            jobs.append((k,network(p),i,5,1))
    for name in ['v1','v2','aligned']:
        for i in range(3):
            net=Actor(hid=64)
            net.load_state_dict(torch.load(OUT/f'{name}_{i}.pt',weights_only=True))
            jobs.append((name,net.eval(),i,1,0))
    rows={k:[] for k,*_ in jobs}
    prior=read(D/'rows.json')
    rng=np.random.default_rng(73)
    for g in groups:
        slots=a.slots(g)
        if g is groups[0]:
            for job in jobs:episode(g,slots,model,*job)
        for j in rng.permutation(len(jobs)):
            job=jobs[j]
            rows[job[0]].extend(episode(g,slots,model,*job))
    report={}
    for k,rs in rows.items():
        if k in ['Common','RSMA','pair_v2']:
            cached={tuple(r[:5]):r for r in prior[k if k!='pair_v2' else 'pair_v2_K5r']}
            for r in rs:
                old=cached[tuple(r[:5])]
                np.testing.assert_allclose(r[:8]+r[9:],old[:8]+old[9:],rtol=0,atol=1e-9)
        report[k]=summarize(rs)
        print(k,report[k])
        if k in ['v1','v2','aligned','pair_v2']:
            per=[summarize([r for r in rs if r[2]==i]) for i in range(3)]
            report[k]['seeds']=per
            if k in ('v1','v2'):
                for i,v in enumerate(per):
                    old=read(OUT/f'{k}_{i}.json')['eval']
                    np.testing.assert_allclose(v['last'],[old[t] for t in ['u100','giou','niou']],rtol=0,atol=1e-9)
    def scene(k):
        return np.array([np.mean([r[5] for r in rows[k] if r[0]==g[0]['sc']]) for g in groups])
    for k in rows:
        if k=='aligned':continue
        diff=scene('aligned')-scene(k)
        hw=student.ppf(.975,20)*diff.std(ddof=1)/np.sqrt(21)
        report['aligned-'+k]=[diff.mean(),diff.mean()-hw,diff.mean()+hw,int(sum(diff>1e-9)),int(sum(diff< -1e-9))]
        print(k,report['aligned-'+k])
    with (OUT/'rows.json').open('x') as f:json.dump(rows,f)
    with (OUT/'summary.json').open('x') as f:json.dump(report,f,indent=2)
if __name__=='__main__':
    l,n,p=single()
    with l,n,p:run()
