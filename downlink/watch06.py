"""Paired one-step diagnosis. Only the learned branch advances the state."""
from .watch01 import *
from .hppo_gae import decide,reference,utility
from .step2b import power
from .watch04 import store
from time import perf_counter as clock
import hashlib
D=a.OUT/'watch06'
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
            rec.update(ids=ids,scene=m.tolist(),seed=x.mean(1).tolist(),ci=[m.mean()-half,m.mean()+half],no_match=sum(r['matches']==0 for r in sample if r['req'] in ('P','M')),no_pack=sum(r['matches']>0 and not r['valid'] for r in sample),extra_ms=np.percentile([r['extra'] for r in sample if r['extra']>0],[50,95]).tolist())
        result[label]=rec
        print(label,len(sample),rec['both'],rec['diff'],rec.get('ci'),flush=True)
    return result

@torch.inference_mode()
def main():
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
            batch=[]
            for g in gs:
                if g[0]['sc']!=s:continue
                a.encode(model,g);tab=reference(g);slots=list(a.slots(g));fr=g[0]['fr']
                cache={}
                for i,net in enumerate(nets):
                    state=a.empty(g);ledger={}
                    for ti,(H,G,post) in enumerate(slots):
                        x=observe(g,state,H,ti);req='idle';back=0;act=w=None;u=[];matches=[];alt=None;extra=0.
                        if x is not None:
                            j,z,_,_=net(x[None],greedy=True)
                            j=j.item();z=z[0].numpy();req='CPM'[int(MT[j])]
                            p0,u=power(j,z,len(g))
                            act,w,back,_=decide(g,state,H,post,ti,j,z)
                            if u:
                                if ti not in cache:
                                    start=clock();c,W=a.fast(g,H,post,ti,'CPM',legacy8=False)
                                    cache[ti]=(c,W,1000*(clock()-start))
                                c,W,extra=cache[ti]
                                matches=[v for v in c if v[0]==req and v[1]==u]
                                alt=a.select(g,state,'CPM',matches)
                                if alt:
                                    aw=W[alt[2]]
                                    pw=(abs(aw)**2).sum(0)/a.PT
                                    assert np.array_equal(pw>0,p0>0)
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
                        new=step(alt,aw,0)[3] if alt else old
                        batch.append(dict(s=s,f=fr,i=i,t=ti,req=req,ids=u,active=x is not None,matches=len(matches),valid=bool(alt),changed=bool(alt and not np.allclose(pw,p0)),extra=extra,old=old,new=new))
                        state,ledger=d,l
            assert len(batch)==150
            store(dest,batch)
        rows.extend(read(dest))
        if num==4:print('pilot',flush=True);review(rows)
    print('all scenes');res=review(rows)
    if not (D/'summary.json').exists():store(D/'summary.json',res)
    else:assert res==read(D/'summary.json')
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
