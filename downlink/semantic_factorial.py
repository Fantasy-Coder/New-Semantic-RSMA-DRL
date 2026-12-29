"""Predictor-only factorial. Frozen packets, no refitting of policies."""
from .error_decomp_2x2 import (a,TRAIN,OUT,Policy,force_pm,power,observe,pick_best)
from .semantic_audit import stats,ROOT,score
from sklearn.base import clone
import numpy as np
import torch,pickle,json
from scipy.stats import t as student
from unittest.mock import patch
from threadpoolctl import threadpool_limits

def data(groups):
    X=[];Y=[];scene=[];objects=[]
    for g in groups:
        for s in g:
            boxes=dict.fromkeys(s['o'],1)
            for k,o in s['o'].items():
                f=o['f'][:6];d,r=f[4:]
                assert d*r>0
                cos=np.clip((d*d+r*r-np.dot(s['xy'],s['xy']))/(2*d*r),-1,1)
                v=np.array([score(s,boxes|{k:j}) for j in (0,1,2,0,4)])
                X.append([*f,cos]);Y.append(v-v[0]);scene.append(s['sc']);objects.append(o)
    return np.array(X),np.array(Y),np.array(scene),objects

def fit(model,groups):
    with (ROOT/'tmp_2b_groups').open('rb') as f:tr=pickle.load(f)
    tx,ty,sc,_=data(tr)
    x,y,dev,obs=data(groups)
    assert set(sc)==set(TRAIN) and not set(sc)&set(dev) and len(y)==5195
    results={}
    for name,n,full in [('A',6,False),('B',6,True),('C',7,False),('D',7,True)]:
        use=np.isin(sc,TRAIN if full else list(a.ar.FIT))
        forest=clone(model).fit(tx[use,:n],ty[use])
        p=forest.predict(x[:,:n])
        if name=='A':
            diff=np.max(abs(p-model.predict(x[:,:6])))
            print('A max difference',diff,flush=True)
            assert diff<1e-12
        for o,v in zip(obs,p):o.setdefault('audit_pred',{})[name]=v
        def diff3(z):return 100*np.stack([z[:,1],z[:,2],z[:,2]-z[:,1]])
        d,e=diff3(p),diff3(y)
        results[name]=dict(n=int(use.sum()),metrics=[stats(i,j) for i,j in zip(d,e)],
            opposite_bias=(d-e)[:,x[:,6]<=-.5].mean(1).tolist(),opposite=int(sum(x[:,6]<=-.5)))
        print(name,[(round(v['mae'],4),round(v['rho'],4)) for v in results[name]['metrics']],flush=True)
    return results

def rank(g,st,act,name):
    val=0.
    for size,items,is_c in act[1]:
        for u,k,j,take,left in items:
            if take==left:
                o=g[u]['o'][k];y=o['audit_pred'][name]
                val+=float((y[j]-y[st[0][u].get(k,0)])*o['rel'])
    return val,act[0][1]

def summary(rows):
    result={}
    for tag,ids in [('search',['search']),('hppo',list('012'))]:
        z=[(r['sc'],r[k]) for r in rows for k in ids]
        sc=np.array([s for s,_ in z])
        def vec(f):return np.array([f(d) for _,d in z])
        def ci(diff):
            y=np.array([diff[sc==s].mean() for s in np.unique(sc)])
            h=student.ppf(.975,len(y)-1)*y.std(ddof=1)/np.sqrt(len(y))
            return [y.mean(),y.mean()-h,y.mean()+h]
        a0=vec(lambda d:d['actual'][d['A']])
        missed=vec(lambda d:d['A']=='C' and d['sem']!='C')
        common=vec(lambda d:d['actual']['C'])
        result[tag]={}
        for name in ['A','B','C','D','sem','oracle']:
            v=vec(lambda d:d['actual'][d[name]])
            changed=vec(lambda d:d[name]!='C')&missed
            result[tag][name]=dict(mean=v.mean(),accuracy=vec(lambda d:d[name]==d['oracle']).mean(),
                loss=(v<common-1e-12).mean(),missed=int(missed.sum()),switched=int(changed.sum()),
                exact=int((changed&vec(lambda d:d[name]==d['sem'])).sum()),
                improved=int((changed&(v>common+1e-12)).sum()),delta=ci(v-a0))
        for k,l in [('D','B'),('D','C')]:
            result[tag][k+'-'+l]=ci(vec(lambda d:d['actual'][d[k]]-d['actual'][d[l]]))
    return result

@torch.inference_mode()
def main():
    model,groups=a.data();metrics=fit(model,groups)
    old=json.loads((OUT/'error_decomp_2x2.json').read_text())
    nets={'search':None}
    for i in range(3):
        net=Policy();net.load_state_dict(torch.load(OUT/f'hppo{i}.pt',weights_only=True))
        net.mode.register_forward_hook(force_pm);nets[str(i)]=net.eval()
    rows=[]
    for g in groups:
        a.encode(model,g)
        state=a.empty(g);led={}
        for t,(H,G,post) in enumerate(a.slots(g)):
            x=observe(g,state,H,t)
            if x is None:continue
            ref=old[len(rows)]
            row=dict(sc=g[0]['sc'],fr=g[0]['fr'],t=t)
            assert all(row[j]==ref[j] for j in row)
            for k,net in nets.items():
                if net is None:c,W=a.fast(g,H,post,t,'CPM')
                else:
                    j,z,_,_=net(x[None].expand(2,-1,-1),greedy=True)
                    h,var,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
                    choices=[power(i,v,len(g)) for i,v in zip([0,*j.tolist()],[None,*z.numpy()])]
                    W=a.ar.beams(h,var,np.stack([p for p,_ in choices]),True)
                    cap=np.partition(a.ar.rates(S,W,a.RES),2,axis=0)[2]
                    c=[(m,ids,cap[i],i) for i,(m,(_,ids)) in enumerate(zip('CPM',choices))]
                acts={m:b for m in 'CPM' if (b:=a.select(g,state,m,c))}
                assert set(acts)==set(ref[k]['actual'])
                # A uses first candidate in original search order on exact ties.
                ordered=sorted(acts,key=lambda m:acts[m][2])
                choices={name:max(ordered,key=lambda m:rank(g,state,acts[m],name)) for name in 'ABCD'}
                for b in acts.values():assert np.isclose(rank(g,state,b,'A')[0],b[0][0],atol=1e-12,rtol=0)
                assert choices['A']==ref[k]['pick_A'],(row['sc'],t,k,[(m,b[0],rank(g,state,b,'A')) for m,b in acts.items()])
                row[k]=dict(**choices,sem=ref[k]['pick_B'],oracle=ref[k]['pick_D'],actual=ref[k]['actual'])
                if net is None:
                    b=acts['C'];nxt=a.apply(state,led,b,'CPM',W[b[2]],G,t)[:2]
            state,led=nxt;rows.append(row)
    assert len(rows)==509
    result=summary(rows)
    (OUT/'semantic_factorial_rows.json').write_text(json.dumps(rows))
    (OUT/'semantic_factorial.json').write_text(json.dumps(dict(metrics=metrics,results=result),indent=2))
    print(result)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
