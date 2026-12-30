"""Allow one fewer private recipient, preserve relative shares. Only the learned branch advances the state."""
from .watch01 import *
from .hppo_gae import decide,reference,utility
from .step2b import power
from .watch04 import store
from time import perf_counter as clock
import hashlib
from math import comb
D=a.OUT/'watch08'
def review(rows):
    ids=sorted(set(r['s'] for r in rows))
    assert len(rows)==150*len(ids)
    result={}
    for label in ['all','M','P','fallback','changed']:
        sample=[r for r in rows if label=='all' or r['req']==label or (label=='fallback' and r['old'][4]) or (label=='changed' and r['changed'])]
        if not sample:continue
        def avg(key):return np.mean([r[key] for r in sample],0)
        diffs=np.array([r['new'][0]-r['old'][0] for r in sample])
        rec=dict(n=len(sample),original=avg('old').tolist(),replacement=avg('new').tolist(),diff=float(diffs.mean()),wins=int(sum(diffs>1e-10)),losses=int(sum(diffs< -1e-10)),both=[sum(r[k][3] for r in sample) for k in ['old','new']])
        if label=='all':
            x=np.array([[np.mean([r['new'][0]-r['old'][0] for r in sample if r['s']==s and r['i']==i]) for s in ids] for i in range(6)])
            m=x.mean(0);half=t.ppf(.975,len(ids)-1)*m.std(ddof=1)/np.sqrt(len(ids))
            rec.update(ids=ids,scene=m.tolist(),seed=x.mean(1).tolist(),ci=[m.mean()-half,m.mean()+half],no_match=sum(r['matches']==0 for r in sample if len(r['ids'])>=2),no_pack=sum(r['matches']>0 and not r['valid'] for r in sample),extra_ms=np.percentile([r['extra'] for r in sample if r['extra']>0],[50,95]).tolist())
        result[label]=rec
        print(label,len(sample),rec['both'],rec['diff'],rec.get('ci'),flush=True)
    return result

@torch.inference_mode()
def main():
    D.mkdir(exist_ok=True)
    plan=read(a.OUT/'watch04/plan.json')
    logs=read(a.OUT/'watch01/round0.json');logs.update(read(a.OUT/'watch03/round0.json'))
    nets=[];prior=[]
    for i in range(6):
        path=next(k for k in plan['weights'] if k.endswith(f'pair{i}.pt'))
        assert hashlib.sha256((a.OUT/path).read_bytes()).hexdigest()==plan['weights'][path]
        net=Policy();net.load_state_dict(torch.load(a.OUT/path,weights_only=True));nets.append(net.eval())
        prior.append({(r['sc'],r['fr'],r['slot']):r for r in logs[f'pair{i}']})
    model,gs=a.data()
    ids=sorted({g[0]['sc'] for g in gs})
    assert len(ids)==21 and not set(ids)&set(TRAIN)
    rows=[]
    for num,s in enumerate(ids):
        dest=D/f'scene{s}.json'
        if not dest.exists():
            prev={(r['f'],r['i'],r['t']):r for r in read(a.OUT/'watch07'/dest.name)}
            batch=[]
            for g in gs:
                if g[0]['sc']!=s:continue
                a.encode(model,g);tab=reference(g);slots=list(a.slots(g));fr=g[0]['fr']

                for i,net in enumerate(nets):
                    state=a.empty(g);ledger={}
                    for ti,(H,G,post) in enumerate(slots):
                        x=observe(g,state,H,ti);req='idle';back=0;act=w=None;u=[];matches=[];alt=None;extra=0.;selected=[]
                        if x is not None:
                            j,z,_,_=net(x[None],greedy=True)
                            j=j.item();z=z[0].numpy();req='CPM'[int(MT[j])]
                            p0,u=power(j,z,len(g))
                            act,w,back,_=decide(g,state,H,post,ti,j,z)
                            eligible=np.flatnonzero(x[:len(g),1].numpy()>0).tolist()
                            if u:
                                assert set(u)<=set(eligible)
                                assert prev[fr,i,ti]['matches']==comb(len(eligible),len(u))
                            if len(u)>=2:
                                start=clock()
                                opts=[u]+[u[:k]+u[k+1:] for k in range(len(u))]
                                ps=np.tile(p0,(len(opts),1))
                                for ix,k in enumerate(u,1):
                                    ps[ix,k+1]=0
                                    ps[ix,1:]*=p0[1:].sum()/ps[ix,1:].sum()
                                    idx=np.add(opts[ix],1)
                                    assert np.allclose(ps[ix,idx]/p0[idx],ps[ix,idx[0]]/p0[idx[0]])
                                assert np.all(ps[:,0]==p0[0]) and np.allclose(ps.sum(1),1)
                                h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,ti)))
                                W=a.ar.beams(h,var,ps,True)
                                cap=np.partition(a.ar.rates(S,W,a.RES),2,axis=0)[2]
                                matches=[(req,v,cap[ix],ix) for ix,v in enumerate(opts)]
                                alt=a.select(g,state,'CPM',matches)
                                extra=1000*(clock()-start)
                                same=a.select(g,state,'CPM',matches[:1])
                                assert (same is None)==bool(back)
                                if same:assert same==act and np.allclose(w,W[0])
                                if alt:
                                    selected=opts[alt[2]]
                                    aw=W[alt[2]]
                                    assert np.allclose((abs(aw)**2).sum(0)/a.PT,ps[alt[2]])
                                    if same and alt[2]:assert alt[0]>same[0]
                        def step(ac,beam,fallback):
                            if ac:
                                assert np.isclose((abs(beam)**2).sum(),a.PT)
                                a.wire(g,ac)
                            d,l,st=a.apply(state,ledger,ac,'CPM',beam,G,ti)
                            y=[a.ref.score_std_and_near15(v,r) for v,r in zip(g,d[0])]
                            both=int(st.get('sent_c',0)>0 and st.get('sent_p',0)>0)
                            return d,l,st,[100*utility(tab,d[0]),100*np.mean([v[0] for v in y]),100*np.mean([v[1] for v in y if v[1]!=None]),both,fallback,st.get('eff_c',0),st.get('eff_p',0),int(ac is not None and ac[3][-1]=='M')]
                        d,l,st,old=step(act,w,back)
                        r=prior[i][s,fr,ti+1]
                        assert st==r['stats'] and back==r['fallback'] and old[:3]==[100*r[k] for k in ('driving','iou','near')] and (act[3][-1] if act else 'idle')==r['mode']
                        assert prev[fr,i,ti]['old']==old and prev[fr,i,ti]['ids']==u
                        removed=None;own=0.
                        new=old
                        if alt:
                            nd,_,_,new=step(alt,aw,0)
                            if selected!=u:
                                removed,=set(u)-set(selected)
                                def single(st):
                                    return 100*utility([tab[removed]],[st[0][removed]])
                                own=single(nd)-single(d)
                            else:assert new==old
                        assert old[3]==old[7] and new[3]==new[7]
                        batch.append(dict(s=s,f=fr,i=i,t=ti,req=req,ids=u,removed=removed,own=own,eligible=eligible if x is not None else [],active=x is not None,matches=len(matches),valid=bool(alt),selected=selected,changed=bool(alt and selected!=u),extra=extra,old=old,new=new))
                        state,ledger=d,l
            assert len(batch)==150
            store(dest,batch)
        rows.extend(read(dest))
        if num==4:
            print('pilot',flush=True);review(rows)
            if '--pilot' in sys.argv:return
    print('all scenes');res=review(rows)
    if not (D/'summary.json').exists():store(D/'summary.json',res)
    else:assert res==read(D/'summary.json')
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
