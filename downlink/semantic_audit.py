"""Frozen predictor audit. No fitting; no val/test. python -B -m downlink.semantic_audit"""
from . import step2a as a
from .joint_screen import score
from .step2b_data import ROOT,TRAIN
import json,pickle,collections
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from scipy.stats import t
P=a.OUT/'hppo_pilot'
def stats(x,y):
    mask=np.abs(y)>1e-12
    return dict(n=len(x),mae=np.abs(x-y).mean(),bias=(x-y).mean(),rho=spearmanr(x,y).statistic,
                nonzero=int(mask.sum()),flip=np.mean((x*y)[mask]<0),zero=np.mean(~mask),negative=np.mean(y<0))
def audit():
    model,groups=a.data()
    assert len(groups)==105 and not set(TRAIN)&{g[0]['sc'] for g in groups}
    with (ROOT/'tmp_2b_groups').open('rb') as f:tr=pickle.load(f)
    assert {g[0]['sc'] for g in tr}==set(TRAIN)
    train=np.array([[s['sc'],*o['f'][:6]] for g in tr for s in g for o in s['o'].values()])
    fit=train[np.isin(train[:,0],list(a.ar.FIT)),1:]
    assert len(fit)==model.estimators_[0].tree_.n_node_samples[0]
    out=dict(train=[len(fit),len(train)],trees=len(model.estimators_),leaf=model.min_samples_leaf)
    X=[];Y=[];local=[];feat=[];other=[];weights=[];angles=[]
    for g in groups:
        a.encode(model,g)
        for s in g:
            boxes=dict.fromkeys(s['o'],1)
            for k,o in s['o'].items():
                def diff(v):return np.array([v[1]-v[0],v[2]-v[0],v[2]-v[1]])*100
                X.append(diff(o['base']))
                Y.append(diff([score(s,boxes|{k:j}) for j in range(3)]))
                other.append(diff([score(s,{k:j}) for j in range(3)]))
                local.append(o['f'][6]);feat.append(o['f'][:6]);weights.append(o['rel'])
                u=o['raw'].mean(0);v0=u-s['xy']
                angles.append(np.dot(u,v0)/max(1e-9,np.linalg.norm(u)*np.linalg.norm(v0)))
    x,y,v=map(np.array,(X,Y,other));local=np.array(local);weights=np.array(weights)
    out['raw']=[stats(i,j) for i,j in zip(x.T,y.T)]
    out['weighted']=[stats(i*weights,j*weights) for i,j in zip(x.T,y.T)]
    out['other_local']=[stats(i,j) for i,j in zip(y.T,v.T)]
    out['by_local']={}
    for lo,hi in [(0,1),(1,10),(10,50),(50,1e9)]:
        q=(local>=lo)&(local<hi)
        out['by_local'][lo]=[int(q.sum()),x[q].mean(0).tolist(),y[q].mean(0).tolist(),np.abs(x[q]-y[q]).mean(0).tolist()]
    angles=np.array(angles)
    out['angle']={}
    for lo,hi in [(-1.01,-.5),(-.5,.5),(.5,1.01)]:
        q=(angles>=lo)&(angles<hi)
        out['angle'][lo]=[int(q.sum()),(x[q]-y[q]).mean(0).tolist()]
    std=fit.std(0)
    out['coverage']=[np.percentile(cKDTree(z/std).query(np.array(feat)/std)[0],[50,90]).tolist() for z in (fit,train[:,1:])]
    rows=json.loads((P/'error_decomp_2x2.json').read_text())
    old=json.loads((P/'mode_check.json').read_text())
    assert len(rows)==len(old)==509
    for group,keys in [('search',['search']),('hppo',list('012'))]:
        q=[]
        for r,m in zip(rows,old):
            assert all(r[k]==m[k] for k in ('sc','fr','t'))
            for k in keys:
                d=r[k];aa,bb,cc,dd=[d['pick_'+j] for j in 'ABCD'];z=d['actual']
                assert z==m[k]['actual'] and aa==m[k]['pick'] and z[dd]==max(z.values())
                q.append((r['sc'],r['t'],aa+bb,z[bb]-z[aa],z[cc]-z[aa],z[dd]-z[aa]))
        def summarize(u):
            f=[r[3] for r in u if r[2][0]!=r[2][1]]
            return [len(u),len(f),sum(v>1e-10 for v in f),sum(v< -1e-10 for v in f),round(sum(f),5)]
        by=np.array([np.mean([r[3:] for r in q if r[0]==sc],0) for sc in sorted(set(r[0] for r in q))])
        b,c,d=by.T;dif=b-c
        h=t.ppf(.975,20)*dif.std(ddof=1)/np.sqrt(21)
        out[group]=dict(total=summarize(q),slots=[summarize([r for r in q if r[1]==i]) for i in range(5)],
            switches={p:summarize([r for r in q if r[2]==p]) for p in sorted(set(r[2] for r in q)) if p[0]!=p[1]},
            B_C=[dif.mean(),dif.mean()-h,dif.mean()+h],symmetric_sem_share=(b+d-c).mean()/2/d.mean())
    (P/'semantic_audit.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
if __name__=='__main__':audit()
