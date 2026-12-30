from .alpha_local import *
from .droo_fair_audit import heuristic_topk
out=a.OUT/'alpha_fair'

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

def run():
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    jobs=[(k,k,None,-1,1,0) for k in ['Common','RSMA']]
    for k in ['heur95','bc','hppo','pair_v2']:
        for i in ([-1] if k=='heur95' else range(3)):
            net=None if i<0 else load_net(k,i)
            for K,b in [(5,0),(5,1),(2,1)]:
                jobs.append((k+f'_K{K}'+('r' if b else ''),k,net,i,K,b))
    model,gs=a.data()
    assert len(gs)==105 and len({g[0]['sc'] for g in gs})==21 and not set(TRAIN)&{g[0]['sc'] for g in gs}
    rows=collections.defaultdict(list);rng=np.random.default_rng(123);seen=set()
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):
        for n,ix in enumerate(rng.permutation(len(gs))):
            g=gs[ix];slots=a.slots(g)
            if len(g) not in seen:
                for job in jobs:episode(g,slots,model,*job[1:])
                seen.add(len(g))
            for j in rng.permutation(len(jobs)):
                key,*args=jobs[j];rows[key].extend(episode(g,slots,model,*args))
            if n%20==0:print(n)
    with (out/'rows.json').open('x') as f:json.dump(rows,f,default=lambda x:x.item())
if __name__=='__main__' and not (out/'rows.json').exists():run()

def report():
    raw=json.loads((out/'rows.json').read_text())
    old=json.loads((a.OUT/'droo_fair/summary.json').read_text())['summary']
    lines=['method seed utility global near p50 p95 five_p50 changed dual_tx dual_rx private_pct total'];sc={}
    for k in sorted(raw):
        x=np.array(raw[k]);sc[k]=np.array([x[x[:,0]==s,5].mean() for s in np.unique(x[:,0])])
        assert len(sc[k])==21
        for i in [None,*np.unique(x[:,2])]:
            z=x if i is None else x[x[:,2]==i]
            if i is not None:
                assert len(z)==525
                if k in old and i>=0:assert abs(z[:,5].mean()-old[k]['seeds'][int(i)]['driving'])<1e-10
            m=z[z[:,8]>0]
            v=[*z[:,5:8].mean(0),*np.percentile(m[:,8],[50,95]),np.median(m[m[:,16]==5,8]),z[:,9].sum(),sum(z[:,10:12].min(1)>0),sum(z[:,14:16].min(1)>0),100*z[:,13].sum()/z[:,12:14].sum(),len(z)]
            lines.append(f'{k} {i} '+str(np.round(v,6).tolist()))
    prev=np.array(json.loads((a.OUT/'alpha_local/rows.json').read_text()))
    for arm,key in enumerate(['pair_v2_K5','pair_v2_K5r']):
        def sortrows(z):return sorted(tuple(np.delete(r[:16],8)) for r in z)
        np.testing.assert_allclose(sortrows(prev[prev[:,3]==arm]),sortrows(np.array(raw[key])),rtol=0,atol=1e-10)
    p='pair_v2_K5r'
    pairs=[(p,k) for k in ['bc_K5r','heur95_K5r','RSMA','Common']]+[('hppo_K5r','heur95_K5r')]
    for k in ['bc','heur95','pair_v2','hppo']:
        pairs.extend([(k+'_K5r',k+s) for s in ['_K5','_K2r']])
    for l,r in pairs:
        d=sc[l]-sc[r];w=student.ppf(.975,20)*d.std(ddof=1)/np.sqrt(21)
        lines.append(f'{l}-{r} {d.mean():.6f} [{d.mean()-w:.6f},{d.mean()+w:.6f}] W{sum(d>1e-9)} L{sum(d< -1e-9)}')
    (out/'report.txt').write_text('\n'.join(lines))
    print(*[s for s in lines if 'None' in s or ' W' in s or s.startswith('pair_v2_K5r ')],sep='\n')
if __name__=='__main__':report()
