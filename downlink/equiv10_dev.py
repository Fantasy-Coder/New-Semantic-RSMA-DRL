'''CPU-only equivalent fast path for K5, FF, early protection.'''
import time, json, gzip, collections, struct, cv2, psutil, torch
import numpy as np
from unittest.mock import patch
from . import protection10_dev as p
from .protection10_dev import a,d,u,load,run_case
from .stage2_equiv_accel import OFF,COUNT,LINK,MODE_12_G,MODE_OH,U
OUT=a.OUT/'equiv10_dev'

def encode(model,g):
    # Timed from associated local XY returns and relative tracks, never from masks.
    cache={};obs=[];X=[];motion=[]
    for s in g:
        for k,o in s['o'].items():
            if k not in cache:
                q=o['raw'];p=q.astype('f')
                (a,b),(w,v),theta=cv2.minAreaRect(p)
                wire=struct.pack('>HhhHHh',k,*np.rint(np.array([a,b,w,v,theta])*100).astype(int))
                xy=np.rint(cv2.convexHull(p).reshape(-1,2)*20).astype('>i2')
                hull=np.asarray(sorted(set(map(tuple,xy.tolist()))),dtype='>i2')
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
    for tree in model.estimators_:Y+=tree.tree_.predict(X).reshape(Y.shape)
    Y/=len(model.estimators_)
    for o,y,r in zip(obs,Y,rel):
        o['base']=y;o['rel']=float(r)

def features(g,state,H,t):
    n=len(g); X=np.zeros((5,17),np.float32)
    norms=np.linalg.norm(H,axis=1)
    h=H/norms[:,None]
    corr=abs(h@h.conj().T);np.fill_diagonal(corr,0)
    sets=[]
    for i,s in enumerate(g):
        d=state[0][i];p=state[1][i];keys=set();total=bits=box=best=left=0.
        for k,o in s['o'].items():
            old=d.get(k,0);y=o['base'];rel=o['rel']
            if old>=2 or rel<=0:continue
            b=(y[1]-y[old])*rel if old==0 else 0.
            z=(y[2]-y[old])*rel
            if max(b,z)<=0:continue
            keys.add(k);total+=max(b,z);box+=max(b,0);best=max(best,b,z)
            j=1 if b>=z else 2
            bits+=o['c'][j]+48-p.get((k,j),0)
            left+=p.get((k,j),0)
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


from .step2b import USE
indices={j:np.flatnonzero(USE[j])+1 for j in range(1,63)}
users={j:(idx-1).tolist() for j,idx in indices.items()}
def power(j,z,n):
    idx=indices[j]
    v=np.zeros(n+1)
    if j>31:v[0]=1/(1+np.exp(-float(z[0])))
    if len(idx)==1:v[idx[0]]=1-v[0]
    else:
        y=z[idx].astype(float)
        weights=np.exp(y-y.max())
        v[idx]=(1-v[0])*weights/weights.sum()
    return v,users[j].copy()

def graph(net,x):
    f = net.enc(x[:, :, :12]) * x[:, :, :1]
    n = x[:, :, 0].sum(1, keepdim=True)
    pooled = f.sum(1) / n
    active = x[:, :, 1] > 0
    valid = active[:, :, None] & active[:, None, :] & OFF
    compat = (1 - x[:, :, 12:]) * valid
    ctx = torch.cat([
        n / 5,
        active.float().mean(1, keepdim=True),
        compat.amax((1, 2))[:, None],
        (compat.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1))[:, None],
    ], 1)
    lm = net.mode(torch.cat([pooled, ctx], 1))
    lmp = lm.log_softmax(1)[0]

    count = COUNT
    groups = (U @ f) / count[:, None]  # (1, 31, hid)
    corr = x[:, :, 12:]
    pair = ((U @ corr) * U).sum(2) / (count * (count - 1)).clamp_min(1)
    extra = torch.stack([count.expand_as(pair) / 5, pair], 2)  # (1, 31, 2)
    bad = (x[:, :, 1] <= 0).float() @ U.T > 0  # (1, 31)

    # Batched modes (1, 2) -> (2, 31, ...)
    g_exp = groups.expand(2, -1, -1)
    e_exp = extra.expand(2, -1, -1)
    lg = net.group(torch.cat([g_exp, MODE_12_G, e_exp], 2)).squeeze(2)  # (2, 31)
    lg = lg.masked_fill(bad.expand(2, -1), -1e9)
    lgp = lg.log_softmax(1)  # (2, 31)
    joint = torch.stack([lmp[1] + lgp[0], lmp[2] + lgp[1]], 0)  # (2, 31)


    order=torch.argsort(joint.flatten(),descending=True,stable=True)[:4]
    order=order[~bad[0,order%31]]
    j_t=order+1
    m_t=order//31+1
    q_t=order%31
    M=order.size(0)
    mode_oh = MODE_OH[m_t]  # (M, 3)
    cc = torch.cat([groups[0, q_t], mode_oh], 1)  # (M, hid+3)
    alpha = net.alpha(torch.cat([pooled.expand(M, -1), cc, extra[0, q_t]], 1))  # (M, 1)
    links = (corr.expand(M, -1, -1) @ LINK[j_t]) / count[q_t, None, None]  # (M, 5, 1)
    f_exp = f.expand(M, -1, -1)  # (M, 5, hid)
    cc_exp = cc[:, None, :].expand(M, 5, -1)  # (M, 5, hid+3)
    v = net.private(torch.cat([f_exp, cc_exp, links], 2)).squeeze(2)  # (M, 5)

    return j_t,torch.cat([alpha,v],1)

class Candidate(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,x):return graph(self.net,x)

def compile_net(net):
    ex=torch.ones(1,5,17)
    return torch.jit.freeze(torch.jit.trace(Candidate(net).eval(),ex,check_trace=False),optimize_numerics=False)

def top(net,x,K):
    assert K==5
    ids,z=net(x)
    return list(zip(ids.tolist(),z.numpy()))

def main():
    assert a.ar.phy.PT == a.PT and a.ar.N == a.NOISE and a.RES == 1e-4
    assert not list(OUT.glob('round*.gz'))
    proc = psutil.Process()
    proc.cpu_affinity([2])

    assert psutil.sensors_battery().power_plugged


    old = load(u.OUT / 'raw.json.gz')
    ref = {(e['sc'], e['seed']): e for e, _ in old['episodes']
           if e['fr'] == 50 and e['method'] == 'K5r' and e['arm'] == 'FF'}
    expected = {(sc, s): h for (sc, fr, name, s), _, h in
                load(a.OUT / 'timing5_dev/round0.json.gz')['records']
                if fr == 50 and name == 'K5r'}
    assert len(ref) == len(expected) == 126
    model, gs = d.dev()
    gs = [g for g in gs if g[0]['fr'] == 50]
    assert len(gs) == 21
    for g in gs:
        a.encode(model, g)
    cases = [(g, a.slots(g)) for g in gs]
    jobs = {}
    for kind, seed, path in d.paths():
        if kind == 'pair_v2':
            assert d.digest(path) == old['hashes'][f'pair_v2_{seed}']
            jobs[seed] = ('K5r', kind, d.network(path), seed, 5, 1)
    assert set(jobs) == set(range(6))
    fast={i:(j[0],j[1],compile_net(j[2]),*j[3:]) for i,j in jobs.items()}
    defaults=(p.f2.encode,p.q.obs_fn,p.learned_topk_batched,p.q.power)
    def execute(i,s,opt):
        enc,obs,fn,pw=(encode,features,top,power) if opt else defaults
        with patch.object(p.f2,'encode',enc),patch.object(p.q,'obs_fn',obs),patch.object(p,'learned_topk_batched',fn),patch.object(p.q,'power',pw):
            ep,flags,h=run_case(model,cases[i],(fast if opt else jobs)[s],'early')
        return ep.pop('slot_ms'),(ep,flags,h)
    prev={(x['ep']['sc'],x['ep']['seed']):x['actions'] for x in load(a.OUT/'protection10_dev/round0.json.gz')['records'] if x['policy']=='early'}
    refs={}
    for i,(g,_) in enumerate(cases):
        for s in jobs:
            _,orig=execute(i,s,False)
            before=p.f2.fields(g)
            assert orig[2]==prev[g[0]['sc'],s]
            xx=features(g,a.empty(g),cases[i][1][0][0],0)
            if xx is not None:
                assert torch.equal(xx,defaults[1](g,a.empty(g),cases[i][1][0][0],0))
                with torch.inference_mode():
                    for (j,z),(jj,zz) in zip(defaults[2](jobs[s][2],xx[None],5),top(fast[s][2],xx[None],5),strict=True):
                        assert j==jj and np.array_equal(z,zz),(j,jj,z,zz)
                        assert np.array_equal(defaults[3](j,z,len(g))[0],power(j,z,len(g))[0])
            _,new=execute(i,s,True)
            assert before==p.f2.fields(g),(i,s,'encoding')
            assert orig==new,(i,s,'actions', [x==y for x,y in zip(orig[2],new[2])])
            refs[i,s]=orig
    print('630 slots exact',flush=True)
    start=time.perf_counter()
    j=0
    while time.perf_counter()-start<30:
        execute((j//2)%21,(j//2)%6,j%2)
        j+=1
    rng=np.random.default_rng(20270103)
    for rep in range(5):
        records=[]
        for b in rng.permutation(126):
            i,s=divmod(int(b),6)
            for opt in rng.permutation(2).tolist():
                ms,result=execute(i,s,opt)
                assert result==refs[i,s]
                records.append(dict(opt=opt,ep=dict(result[0],slot_ms=ms),actions=result[2]))
        with gzip.open(OUT/f'round{rep}.json.gz','xt') as fp:
            json.dump(records,fp,default=lambda v:v.item(),allow_nan=False)
        print(rep,'verified',flush=True)

if __name__=='__main__':
    l,n,w=d.single()
    with l,n,w:main()
