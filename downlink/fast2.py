from .equiv_beams import replay,episode_lexico,dev,a,q,requests,paths,network,single,pct,canonical
from .hppo_gae import U,UT
import torch,struct,cv2,json,numpy as np
from unittest.mock import patch
OFF=~torch.eye(5,dtype=torch.bool)[None]
COUNT=U.sum(1)
LINK=UT[:,:,None]
MODES=torch.eye(3).split(1)
OUT=a.OUT/'fast2'
@torch.no_grad()
def learned_topk(net, x, K):
    """Return top-(K-1) non-Common (j, z) by exact 3-level log-probability."""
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
    groups = (U @ f) / count[:, None]
    corr = x[:, :, 12:]
    pair = ((U @ corr) * U).sum(2) / (count * (count - 1)).clamp_min(1)
    extra = torch.stack([count.expand_as(pair) / 5, pair], 2)
    bad = (x[:, :, 1] <= 0).float() @ U.T > 0

    cands = []
    for m_idx in (1, 2):
        mode_oh = MODES[m_idx]
        lg = net.group(torch.cat([groups, mode_oh[:, None].expand(-1, 31, -1), extra], 2)).squeeze(2)
        lg = lg.masked_fill(bad, -1e9)
        lgp = lg.log_softmax(1)[0]
        valid_q = torch.nonzero(~bad[0], as_tuple=False).flatten().tolist()
        for q in valid_q:
            score = float((lmp[m_idx] + lgp[q]).item())
            j = 1 + q + (31 if m_idx == 2 else 0)
            cands.append((score, j, m_idx, q))
    cands.sort(key=lambda z: -z[0])
    out = []
    for _, j, m_idx, q in cands[:max(K - 1, 0)]:
        mode_oh = MODES[m_idx]
        cc = torch.cat([groups[0:1, q], mode_oh], 1)
        alpha = net.alpha(torch.cat([pooled, cc, extra[0:1, q]], 1))
        link = (corr @ LINK[j]) / count[q, None, None]
        v = net.private(torch.cat([f, cc[:, None].expand(-1, 5, -1), link], 2)).squeeze(2)
        mu = torch.cat([alpha, v], 1)[0].numpy()
        out.append((j, mu))
    return out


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
    for tree in model.estimators_:Y+=tree.predict(X,check_input=False)
    Y/=len(model.estimators_)
    for o,y,r in zip(obs,Y,rel):
        o['base']=y;o['rel']=float(r)

def fields(g):
    return canonical([(o['bytes'],o['c'],o['base'],o['rel']) for s in g for o in s['o'].values()])

@torch.inference_mode()
def run():
    model,gs=dev()
    jobs=[(k,k,network(p),i,5,1) for k,i,p in paths() if k=='pair_v2']
    variants=[(q,'learned_topk',q.learned_topk),(q,'learned_topk',learned_topk),(a,'encode',encode)]
    cases=[]
    for g in gs:
        if g[0]['fr']!=50:continue
        a.encode(model,g)
        expected=fields(g)
        encode(model,g)
        assert fields(g)==expected
        slots=a.slots(g)
        req=requests(g)[0]
        cases.extend((g,slots,model,j,req,'lexico_s5') for j in jobs)
    assert len(cases)==126
    for args in cases:
        ref=replay(args,True)
        for v in variants[1:]:
            with patch.object(*v):assert replay(args,True)==ref
    print('630 slots matched')
    rows=[]
    with patch.object(q,'episode_lexico',episode_lexico):
        for v in variants:
            with patch.object(*v):q.trace_arm_lex(*cases[0])
        for t in range(2):
            for i,args in enumerate(cases):
                order=np.roll(np.arange(3),i)[::1-2*t]
                for j in order:
                    with patch.object(*variants[j]):r=q.trace_arm_lex(*args)
                    rows.append([t,i,int(j),r['act_ms']])
    for j in range(3):
        for first in [False,True]:
            runs=[[x for t,i,k,y in rows if k==j and t==rep for x in (y[:1] if first else y)] for rep in range(2)]
            print(j,first,list(map(pct,runs)),pct(sum(runs,[])))
    with (OUT/'times.json').open('x') as f:json.dump(rows,f)
if __name__=='__main__':
    l,n,p=single()
    with l,n,p:run()
