import gzip,json,time,hashlib,collections
from unittest.mock import patch
import numpy as np
import torch
from .tail_ff import setup,p,d,a,mon
from . import equiv10_dev as fast
out=a.OUT/'joint_speed_dev'

def encode(model,g):
    fast.encode(model,g)
    # Rebuild for every snapshot, inside the first-slot clock.
    for s in g:
        rows=[]
        for k,o in s['o'].items():
            if o['rel']<=0: continue
            y0,y1,y2=map(float,o['base'][:3])
            r=o['rel']
            b,z=(y1-y0)*r,(y2-y0)*r
            j=1 if b>=z else 2
            rows.append((k,((max(b,z),max(b,0.),j,o['c'][j]+48),
                            ((y2-y1)*r,0.,2,o['c'][2]+48))))
        s['_joint_rows']=rows

def features(g,state,H,t):
    n=len(g); X=np.zeros((5,17),np.float32)
    norms=np.linalg.norm(H,axis=1)
    h=H/norms[:,None]
    corr=abs(h@h.conj().T);np.fill_diagonal(corr,0)
    sets=[]
    for i,s in enumerate(g):
        done,partial=state[0][i],state[1][i]
        keys=set();total=bits=box=best=left=0.
        for k,levels in s['_joint_rows']:
            old=done.get(k,0)
            if old>=2:continue
            gain,b,j,size=levels[old]
            if gain<=0:continue
            keys.add(k);total+=gain;box+=b;best=max(best,gain)
            sent=partial.get((k,j),0)
            bits+=size-sent;left+=sent
        sets.append(keys)
        X[i,:10]=[1,len(keys)/10,total*8,box*8,best*25,bits/4000,left/500,
                   (10*np.log10(a.PT*norms[i]**2/a.NOISE)-40)/20,corr[i].max(),corr[i].mean()]
    if not any(sets):return None
    seen=collections.Counter(k for ks in sets for k in ks)
    for i,ks in enumerate(sets):
        X[i,10]=sum(seen[k]>1 for k in ks)/max(len(ks),1)
        X[i,11]=t/4
    X[:n,12:12+n]=corr
    return torch.from_numpy(X)

def main():
    assert __debug__ and not list(out.glob('round*'))
    model,cases,job,ref=setup()
    assert len(cases)==105
    jit=(*job[:2],fast.compile_net(job[2]),*job[3:])
    defaults=p.f2.encode,p.q.obs_fn,p.learned_topk_batched,p.q.power
    def obs(*args):
        x=features(*args);y=defaults[1](*args)
        assert (x is None and y is None) or torch.equal(x,y)
        return x
    def top(net,x,K):
        l=fast.top(net,x,K);r=defaults[2](job[2],x,K)
        assert len(l)==len(r) and all(i==j and np.array_equal(u,v) for (i,u),(j,v) in zip(l,r))
        return l
    def power(*args):
        x,i=fast.power(*args);y,j=defaults[3](*args)
        assert np.array_equal(x,y) and list(i)==list(j)
        return x,i
    def run(i,arm,opt,check=False):
        enc,o,f,w=((encode,obs,top,power) if check else (encode,features,fast.top,fast.power)) if opt else defaults
        with patch.object(p.f2,'encode',enc),patch.object(p.q,'obs_fn',o),patch.object(p,'learned_topk_batched',f),patch.object(p.q,'power',w):
            e,flags,h=p.run_case(model,cases[i],jit if opt else job,arm)
        ms=e.pop('slot_ms')
        r=ref[e['sc'],e['fr'],arm]
        assert e==r['ep'] and h==r['actions'] and list(map(list,flags))==r['flags']
        return [e['sc'],e['fr'],arm,opt,ms]
    for i,(g,_) in enumerate(cases):
        for arm in p.ARMS:
            run(i,arm,False)
            before=p.f2.fields(g)
            run(i,arm,True,True)
            assert before==p.f2.fields(g)
    print('preflight passed',flush=True)
    start=time.perf_counter();i=0
    while time.perf_counter()-start<20:
        for v in [True,False]:run(i%105,p.ARMS[i%4],v)
        i+=1
    rng=np.random.default_rng(20270105)
    digest=hashlib.sha256((p.OUT/'seed0.json.gz').read_bytes()).hexdigest()
    for r in range(5):
        rows=[];logs=[mon.sample()]
        for i in rng.permutation(105):
            for arm in rng.permutation(p.ARMS).tolist():
                for opt in rng.permutation([True,False]).tolist():
                    rows.append(run(i,arm,opt))
            if len(rows)%120==0:logs.append(mon.sample())
        with gzip.open(out/f'round{r}.json.gz','xt',encoding='utf8') as stream:
            json.dump(dict(rows=rows,logs=logs,reference=digest),stream,default=lambda x:x.item())
        print('round',r+1,len(rows),flush=True)
if __name__=='__main__':
    x,y,z=d.single()
    with x,y,z:main()

