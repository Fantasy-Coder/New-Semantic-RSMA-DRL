"""Step 2A: frozen Step 1 NoFB-Rel. No fitting. Run from repository root."""
import json, time, itertools, collections, os, sys, platform
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
from . import stage3_step1_fixed as ref
from . import audit_radio as ar
from .ppo_data import read

TAGS={'OMA-TDMA':'OMA','SDMA':'P','NOMA-2U':'N','Common':'C','Switch':'CP','RSMA':'CPM'}
PT=10**(-.6)*.009
NOISE=180000*10**(-19.5)
RES=.0001
EXTRA=(.5,.75,.85,.90,.95,.97,.985,.99)
OUT=ar.OUT
def data():
    model,groups=read('train')
    motion=json.loads((ar.ROOT/'tmp_motion_audit.json').read_text())
    for g in groups:
        key=str(g[0]['sc'])+'/'+str(g[0]['fr'])
        for s,i in zip(g,motion[key],strict=True):
            for k,o in s['o'].items():
                o['motion']=motion[f'{key}/{i}/{k}']
    return model,[g for g in groups if g[0]['sc'] not in ar.FIT]

def semantic(model,g):
    obs=[o for s in g for o in s['o'].values()]
    X=np.array([o['f'][:6] for o in obs],dtype=np.float32)
    dv=np.array([o['motion'] for o in obs])
    d,v=dv[:,0],dv[:,1]
    t=np.clip(-(d*v).sum(1)/np.maximum((v*v).sum(1),1e-9),0,2)
    rel=np.maximum(0,1-np.linalg.norm(d+t[:,None]*v,axis=1)/30)
    for o,y,r in zip(obs,model.predict(X),rel):
        o['base']=y
        o['rel']=float(r)
def slots(g):
    s=g[0]
    return ref.make_block_fading_slots(g,s['sc'],s['fr'],True,4.,.02)[2]
def seed(g,t):
    return [73,g[0]['sc'],g[0]['fr']]+([t] if t else [])
def original(g,H,post,t):
    rng=seed(g,t)
    with patch.object(ar,'posterior',post):
        p,_,c,w=ar.plan(g,H,.02,rng,refine=True,residual=RES)
        a,b,d=ref.build_extra_mixed_candidates(g,H,.02,rng,RES,EXTRA)
        n=ref.build_noma_candidates_fair(g,H,.02,rng,RES)
    return np.vstack((p,a)),np.vstack((c,b)),np.vstack((w,d)),n
def candidates(p,c):
    return [('C' if row[0]==1 else 'P' if row[0]==0 else 'M',np.flatnonzero(row[1:]>0).tolist(),c[i],i) for i,row in enumerate(p)]
def select(g,state,pol,cand):
    if pol=='N':return ref.select_noma_action(g,state,cand,(1,2),'nofb_rel')
    return ref.select_rsma_action(g,state,cand,pol,(1,2),'nofb_rel')
def apply(state,ledger,act,pol,w,G,t):
    if act is None:return state,ledger,{}
    packets=act[1]
    if pol=='N':
        return ref.step_noma_ledger(state,packets,w,ref.noma_actual_rates(G,w,RES),ledger,t)
    return ref.step_rsma_ledger(state,packets,ar.rates(G[None],w[None],RES)[0,0],ledger,t)
def empty(g):return ([{} for _ in g],[{} for _ in g])
def reference_rows():
    raw=json.loads((OUT/'stage3_step1_fixed_results.json').read_text())
    fixed=json.loads((OUT/'noma_corrected.json').read_text())
    for row,new in zip(raw,fixed,strict=True):
        assert (row['sc'],row['fr'])==(new['sc'],new['fr'])
        row['MA']['NOMA-2U']=new
    return raw

from .step2a_kernels import search,noma
import struct
def fast(g,H,post,t,pol,*,legacy8=False):
    h,var,S=post(g,H,.02,np.random.default_rng(seed(g,t)))
    if pol=='N':
        cand=noma(h,S,RES)
        return cand,cand
    desc,cap,W=search(h,var,S,pol,RES,legacy8=legacy8)
    return [(mode,ids,cap[i],i) for i,(mode,ids) in enumerate(desc)],W

def wire(g,act):
    if not act:return ()
    buffers=[]
    for size,items,is_c in act[1]:
        chunks={}
        for u,k,j,take,left in items:
            a=g[u]['o'][k]['bytes'][j]
            off=len(a)-left//8
            chunks[k,j,off]=struct.pack('>HHH',k*8+j,off,take//8)+a[off:off+take//8]
        raw=b''.join(chunks.values())
        assert len(raw)*8==size
        buffers.append(raw)
    return buffers

def verify(model,groups):
    raw=reference_rows()
    checks=collections.Counter()
    for g,r in zip(groups,raw,strict=True):
        assert (g[0]['sc'],g[0]['fr'])==(r['sc'],r['fr'])
        semantic(model,g)
        states={k:empty(g) for k in TAGS}
        led={k:{} for k in TAGS}
        counts={k:collections.Counter() for k in TAGS}
        for t,(H,G,post) in enumerate(slots(g)):
            p,c,w,n=original(g,H,post,t)
            a=candidates(p,c)
            for k,pol in TAGS.items():
                ctx=(r['sc'],r['fr'],t,k)
                orig=select(g,states[k],pol,n if pol=='N' else a)
                cand,W=fast(g,H,post,t,pol,legacy8=True)
                act=select(g,states[k],pol,cand)
                assert (orig is None)==(act is None),ctx
                ob=beam=None
                if act:
                    assert orig[:2]==act[:2] and orig[3:]==act[3:],ctx
                    ob=(n if pol=='N' else w)[orig[2]]
                    beam=W[act[2]]
                    if pol=='N':
                        assert all(ob[f]==beam[f] for f in ['weak','strong','single','alpha']),ctx
                        assert np.allclose(ob['w'],beam['w'],rtol=1e-10,atol=1e-12),ctx
                        if ob['single']:
                            items=act[1][1][1]
                            checks['noma_double']+=int(len(set(x[1] for x in items))<len(items))
                    else:
                        assert np.allclose(ob,beam,rtol=1e-10,atol=1e-12),ctx
                    assert wire(g,act)==wire(g,orig)
                old=apply(states[k],led[k],orig,pol,ob,G,t)
                new=apply(states[k],led[k],act,pol,beam,G,t)
                assert new==old,ctx
                states[k],led[k],st=new; counts[k].update(st)
                y=np.mean([ref.score_std_and_near15(s,d)[0] for s,d in zip(g,states[k][0])])
                assert abs(y-r['MA'][k]['slot_mean'][t])<1e-12,ctx
                checks[k]+=1
        for k in TAGS:
            assert counts[k]==collections.Counter(r['MA'][k]['stats']),(r['sc'],r['fr'],k)
    print('validated',checks,flush=True)
    return dict(checks)

if __name__=='__main__' and '--verify' in sys.argv:
    with threadpool_limits(1),patch.object(ar,'N',NOISE),patch.object(ar.phy,'PT',PT):
        verify(*data())
import cv2
def encode(model,g):
    # Timed from associated local XY returns and relative tracks, never from masks.
    cache={};obs=[];X=[];motion=[]
    for s in g:
        for k,o in s['o'].items():
            if k not in cache:
                q=o['raw'];p=q.astype('f')
                (a,b),(w,v),theta=cv2.minAreaRect(p)
                wire=struct.pack('>HhhHHh',k,*np.rint(np.array([a,b,w,v,theta])*100).astype(int))
                hull=np.unique(np.rint(cv2.convexHull(p).reshape(-1,2)*20).astype('>i2'),axis=0)
                payload=struct.pack('>HB',k,len(hull))+hull.tobytes()
                pos=q.mean(0)
                cache[k]=({1:wire,2:payload},[len(q),round(w*100)/100,round(v*100)/100,len(hull)],pos)
            o['bytes'],f,pos=cache[k]
            o['c']=[0,96,8*len(o['bytes'][2])]
            X.append(f+[np.linalg.norm(pos-s['xy']),np.linalg.norm(pos)])
            obs.append(o);motion.append(o['motion'])
    if not obs:return
    dv=np.array(motion);d,v=dv[:,0],dv[:,1]
    t=np.clip(-(d*v).sum(1)/np.maximum((v*v).sum(1),1e-9),0,2)
    rel=np.maximum(0,1-np.linalg.norm(d+t[:,None]*v,axis=1)/30)
    X=np.array(X,dtype=np.float32)
    # Same forest, fixed tree order; avoid sklearn job dispatch on one CPU thread.
    Y=np.zeros((len(X),model.n_outputs_))
    for tree in model.estimators_:Y+=tree.predict(X,check_input=False)
    Y/=len(model.estimators_)
    for o,y,r in zip(obs,Y,rel):
        o['base']=y;o['rel']=float(r)

def front_check(model,groups):
    for g in groups:
        semantic(model,g)
        before=[(o['base'].copy(),o['bytes'][1],o['bytes'][2],o['rel']) for s in g for o in s['o'].values()]
        encode(model,g)
        for prev,o in zip(before,[o for s in g for o in s['o'].values()],strict=True):
            assert np.array_equal(prev[0],o['base']) and prev[1:]==(o['bytes'][1],o['bytes'][2],o['rel'])

def measure(model,g,draws,tag,r):
    pol=TAGS[tag];state=empty(g);ledger={};out=[]
    for t,(H,G,post) in enumerate(draws):
        start=time.perf_counter_ns()
        if not t:encode(model,g)
        front=time.perf_counter_ns()
        active=any(o['base'][j]>o['base'][d.get(k,0)] and o['rel']>0
                   for s,d in zip(g,state[0]) for k,o in s['o'].items() for j in (1,2) if j>d.get(k,0))
        if active:cand,W=fast(g,H,post,t,pol,legacy8=True)
        planned=time.perf_counter_ns()
        act=select(g,state,pol,cand) if active else None
        beam=(W[act[2]] if pol=='N' else W[act[2]].copy()) if act else None
        packet=wire(g,act)
        end=time.perf_counter_ns()
        state,ledger,st=apply(state,ledger,act,pol,beam,G,t)
        y=np.mean([ref.score_std_and_near15(s,d)[0] for s,d in zip(g,state[0])])
        assert abs(y-r['MA'][tag]['slot_mean'][t])<1e-12
        out.append([r['sc'],r['fr'],tag,t+1,int(active),int(bool(act)),(front-start)/1e6,
                    (planned-front)/1e6,(end-planned)/1e6,(end-start)/1e6])
    return out

def benchmark(model,groups,rounds=3):
    raw=reference_rows()
    front_check(model,groups)
    print('front OK',flush=True)
    cases=[(g,slots(g),r) for g,r in zip(groups,raw,strict=True)]
    for size in sorted(set(len(g) for g in groups)):
        g,draws,r=next(x for x in cases if len(x[0])==size)
        for tag in TAGS:measure(model,g,draws,tag,r)
    rows=[];rng=np.random.default_rng(236)
    for rep in range(rounds):
        for i in rng.permutation(len(cases)):
            g,draws,r=cases[i]
            for tag in rng.permutation(list(TAGS)):
                for row in measure(model,g,draws,tag,r):rows.append([rep]+row)
        print('finished round',rep+1,flush=True)
    summary={}
    for tag in TAGS:
        a=np.array([row[4:] for row in rows if row[3]==tag])
        def pct(x):return np.percentile(x,[50,95]).round(4).tolist()
        summary[tag]=dict(all=pct(a[:,-1]),active=pct(a[a[:,1]==1,-1]),first=pct(a[a[:,0]==1,-1]),
          later=pct(a[(a[:,0]>1)&(a[:,1]==1),-1]),radio=pct(a[a[:,1]==1,-3]),pack=pct(a[a[:,1]==1,-2]),
          front=pct(a[a[:,0]==1,-4]),active_slots=int(a[:,1].sum()/rounds),
          within_1ms_pct=round(float(100*np.mean(a[a[:,1]==1,-1]<=1)),2),
          run_p50_p95=[pct([x[-1] for x in rows if x[3]==tag and x[0]==i and x[5]]) for i in range(rounds)])
        print(tag,summary[tag],flush=True)
    return dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),rounds=rounds,
        stats=summary,columns='run scene frame tag slot active sent front_ms radio_ms pack_ms total_ms'.split(),rows=rows)

if __name__=='__main__' and '--verify' not in sys.argv:
    with threadpool_limits(1),patch.object(ar,'N',NOISE),patch.object(ar.phy,'PT',PT):
        cv2.setNumThreads(1)
        model,groups=data()
        if '--front' in sys.argv:
            front_check(model,groups);print('ok')
        else:
            checks=verify(model,groups)
            report=benchmark(model,groups)
            report['checks']=checks
            (OUT/'step2a_corrected.json').write_text(json.dumps(report),encoding='utf8')
