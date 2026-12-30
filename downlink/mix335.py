from .align_dev import *
from scipy.stats import t as student
out=a.OUT/'mix335'
def report(rows):
    lines=[]
    for desc,f in [('all',lambda r:True),('same',lambda r:r['u']==r['v']),('sameMulti',lambda r:r['u']==r['v'] and len(r['u'])>1),('different',lambda r:r['u']!=r['v']),('size',lambda r:len(r['u'])!=len(r['v'])),('swap',lambda r:r['u']!=r['v'] and len(r['u'])==len(r['v']))]:
        q=[r for r in rows if f(r)]
        lines.append(f'{desc} n={len(q)} net gap sum={sum(r["m"]-r["b"] for r in q):.6f}')
        for k,l in [('m','b'),('alpha','b'),('beta','b'),('otherEq','ownEq'),('both','b')]:
            z=[(r['sc'],r[k]-r[l]) for r in q if r.get(k)!=None and r.get(l)!=None]
            if not z:continue
            s,d=np.array(z).T; ids=np.unique(s);g=len(ids);avg=d.mean()
            hw=student.ppf(.975,g-1)*np.linalg.norm([sum(d[s==i]-avg) for i in ids])*np.sqrt(g/(g-1))/len(s) if g>1 else np.nan
            lines.append(f'{k}-{l} n={len(d)} scenes={g} mean={avg:.6f} CI [{avg-hw:.6f},{avg+hw:.6f}] win={sum(d>1e-9)} loss={sum(d< -1e-9)}')
    print(*lines,sep='\n');(out/'report.txt').write_text('\n'.join(lines))
@torch.inference_mode()
def main():
    src=json.loads((D/'rows.json').read_text())
    targets={(r['sc'],r['fr'],r['t'],r['i']):r for r in src if r['t']<=3 and r.get('net',[''])[0]==r.get('math',[''])[0]=='M'}
    assert len(targets)==335
    nets=[load_net('pair_v2',i) for i in range(3)]
    model,gs=a.data()
    assert len(gs)==105 and not set(TRAIN)&{g[0]['sc'] for g in gs}
    out.mkdir(exist_ok=False);rows=[]
    for g in gs:
        sc,fr=g[0]['sc'],g[0]['fr']
        last=max([k[2] for k in targets if k[:2]==(sc,fr)],default=0)
        if not last:continue
        a.encode(model,g);tab=reference(g);paths=[(a.empty(g),{}) for _ in nets]
        for t,(H,G,post) in enumerate(a.slots(g)[:last]):
            h,v,S=post(g,H,.02,np.random.default_rng(a.seed(g,t)))
            cand,W=a.fast(g,H,post,t,'CPM',legacy8=False)
            for i,net in enumerate(nets):
                st,led=paths[i];x=observe(g,st,H,t)
                if x is None:continue
                c,w=eval_common_cand(h,v,S);cc=[c];ww=[w]
                for j,z in learned_topk(net,x[None],5):
                    p,ids=power(j,z,len(g))
                    ci,wi=eval_pm_cand(h,v,S,p,ids,'M' if j>31 else 'P')
                    cc.append((*ci[:3],len(ww)));ww.append(wi)
                act=a.select(g,st,'CPM',cc)
                ns,nl,_=a.apply(st,led,act,'CPM',ww[act[2]],G,t)
                paths[i]=ns,nl
                key=(sc,fr,t+1,i)
                if key not in targets:continue
                old=targets.pop(key)
                alt=a.select(g,st,'CPM',cand)
                assert act[3][2]==alt[3][2]=='M'
                def decomp(w):
                    p=(abs(w)**2).sum(0)/a.PT
                    return np.flatnonzero(p[1:]>0).tolist(),float(p[0]),p[1:]/p[1:].sum()
                u,A,B=decomp(ww[act[2]]);vv,C,E=decomp(W[alt[2]])
                def score(ids,alpha,beta=None):
                    p=np.zeros(len(g)+1);p[0]=alpha
                    p[np.add(ids,1)]=(1-alpha)*(1/len(ids) if beta is None else beta[ids])
                    assert np.isclose(p.sum(),1)
                    ci,wi=eval_pm_cand(h,v,S,p,ids,'M')
                    ac=a.select(g,st,'CPM',[ci])
                    if not ac:return None
                    nxt,_,_=a.apply(st,led,ac,'CPM',wi,G,t)
                    return float(100*utility(tab,nxt[0]))
                r=dict(sc=sc,fr=fr,t=t+1,i=i,u=u,v=vv,A=A,C=C,B=B.tolist(),E=E.tolist(),b=score(u,A,B),m=score(vv,C,E),alpha=score(u,C,B),ownEq=score(u,A),otherEq=score(vv,A))
                if u==vv:r.update(beta=score(u,A,E),both=r['m'])
                for k,label in [('b','net'),('m','math')]:assert abs(r[k]-old[label][1])<1e-9
                rows.append(r)
    assert not targets
    (out/'rows.json').write_text(json.dumps(rows));report(rows)
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):main()
