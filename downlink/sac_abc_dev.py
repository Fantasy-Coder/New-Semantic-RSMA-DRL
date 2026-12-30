from . import sac_masked_nextstate_p0 as p0, sac_masked_perm_p02 as p2, sac_masked_critic_p1 as p1
from .sac_idle_fix_dev import execute_repaired,eval_common_cand,classify_unsent
from .dev6 import a,single,digest,read,save
from .sac_aligned_eval import summarize
from .driving_objective import reference,utility
from time import perf_counter_ns as clock
from scipy.stats import t as student
from collections import Counter
import torch,numpy as np
D=a.OUT/'sac_abc_dev'

def conflict(g,st,c):
    orders=a.ref.build_orders_v2(g,*st,(1,2),'nofb_rel')
    mode,ids,cap,_=c
    act=a.select(g,st,'C',[('C',[],cap,0)])
    if not act:return {}
    real={(u,k):(j,t) for u,k,j,t,l in act[1][0][1]}
    sim={};room=int(cap[:,0].min())//8*8
    for (k,j,left),users in orders[0]:
        if room<=48:break
        take=min(left,room-48);room-=48+take
        for u,_ in users:sim[u,k]=(j,take)
    def keep(m,strict):
        def ok(u,k,j,l):
            if (u,k) not in m:return True
            b,n=m[u,k]
            return (b==j and n<l) if strict else (b!=j or n<l)
        return [u for u in ids if any(ok(u,*key) for key,_ in orders[u+1])]
    return dict(ids=ids,actual=keep(real,True),loose=keep(real,False),sim=keep(sim,False),mapdiff=real!=sim)

@torch.inference_mode()
def episode(g,model,job,arm):
    key,seed,net,obs=job
    st=a.empty(g);led={};rows=[];events=[];tab=None
    for t,(H,G,post) in enumerate(a.slots(g)):
        start=clock()
        if not t:a.encode(model,g)
        active=any(o['base'][j]>o['base'][d.get(k,0)] and o['rel']>0 for s,d in zip(g,st[0]) for k,o in s['o'].items() for j in (1,2) if j>d.get(k,0))
        act=w=None;event='inactive'
        if active:
            x=obs(g,st,H,t)
            z=net.sample(*(torch.from_numpy(v)[None] for v in p1.encode_obs_np(x,len(g))),greedy=True)[0][0].numpy()
            h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            base,bw,c=execute_repaired(g,st,h,var,S,z,'v2','mask_and_renorm')
            act,w=base,bw
            event='keep' if base else 'empty'
            if (arm!='A' and not base) or (arm=='C' and base and c[0]!='C'):
                cc,cw=eval_common_cand(h,var,S)
                alt=a.select(g,st,'CPM',[cc])
                if alt and (not base or alt[0]>base[0]):
                    act,w=alt,cw
                    event='switch' if base else 'fallback'
        a.wire(g,act)
        ms=(clock()-start)/1e6
        if tab is None:tab=reference(g)
        e=dict(sc=g[0]['sc'],seed=seed,t=t,event=event)
        if active and not base:
            e.update(reason=classify_unsent(g,st,c),check=conflict(g,st,c))
        if event in ('fallback','switch'):
            other=a.apply(st,led,base,'CPM',bw,G,t)[0]
            e['baseU']=100*utility(tab,other[0])
        st,led,r=a.apply(st,led,act,'CPM',w,G,t)
        u=100*utility(tab,st[0])
        if 'baseU' in e:e['delta']=u-e['baseU']
        events.append(e)
        scores=[a.ref.score_std_and_near15(s,d) for s,d in zip(g,st[0])]
        rows.append([g[0]['sc'],50,seed,0,t,u,100*np.mean([i for i,j in scores]),100*np.mean([j for i,j in scores if j is not None]),ms if active else 0,0,*[r.get(k,0) for k in ('sent_c','sent_p','eff_c','eff_p','rx_c','rx_p')],len(g)])
    return rows,events

def run():
    _,gs,m=p1.inputs()
    jobs=[]; hashes={}; old={}
    for k,mod,obs in [('p0',p0,p0.obs_fn),('p02',p2,p2.obs_perm_invariant),('p1',p1,p2.obs_perm_invariant)]:
        old[k]=read(mod.OUT/'rows.json')
        for i in range(3):
            file=mod.OUT/f'sac_{k}_{i}.pt'
            hashes[file.name]=digest(file)
            net=p1.Actor();net.load_state_dict(torch.load(file,weights_only=True))
            jobs.append((k,i,net.eval(),obs))
    rows={k+x:[] for k in old for x in 'ABC'}
    events={name:[] for name in rows}
    rng=np.random.default_rng(421)
    order=[(job,x) for job in jobs for x in 'ABC']
    for job,x in order:episode(gs[0],m,job,x)
    for g in gs:
        for j in rng.permutation(len(order)):
            job,x=order[j];name=job[0]+x
            r,e=episode(g,m,job,x)
            rows[name]+=r;events[name]+=e
    def sort(rs):return sorted(rs,key=lambda r:(r[0],r[2],r[4]))
    ref=read(p1.ALIGNED_OUT/'rows.json')['Common']
    def scene(rs):return np.array([np.mean([r[5] for r in rs if r[0]==g[0]['sc']]) for g in gs])
    def diff(x,y):
        d=scene(x)-scene(y);v=d.mean();h=student.ppf(.975,20)*d.std(ddof=1)/np.sqrt(21)
        return [v,v-h,v+h,int(sum(d>1e-9)),int(sum(d< -1e-9))]
    stats={}
    for k in old:
        np.testing.assert_allclose(np.delete(sort(old[k]),8,1),np.delete(sort(rows[k+'A']),8,1),rtol=0,atol=1e-9)
        for x in 'ABC':
            name=k+x;rs=rows[name];es=events[name]
            stats[name]=dict(**summarize(rs),events=dict(Counter(e['event'] for e in es)),vsCommon=diff(rs,ref),seeds=[summarize([r for r in rs if r[2]==i]) for i in range(3)])
            print(name,stats[name]['mean'],stats[name]['events'],stats[name]['private'],stats[name]['dual'],stats[name]['rx'],stats[name]['ms'],stats[name]['vsCommon'])
        for x,y in ['BA','CB']:
            stats[k+x+y]=diff(rows[k+x],rows[k+y]);print(k+x+y,stats[k+x+y])
    save(D/'result.json',dict(stats=stats,events=events,rows=rows,hashes=hashes))
if __name__=='__main__':
    l,n,p=single()
    with l,n,p:run()
