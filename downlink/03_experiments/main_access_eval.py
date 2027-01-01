from .main_access import *
from scipy.stats import t as student
names=['OMA','N','sdma','full_nofb']

@torch.no_grad()
def run(g,model,net,v):
    rows=[]
    if v in fixed.ARMS:
        r=fixed.replay(rows,[g],model,None,net,v,*fixed.ARMS[v])
        return [r[k] for k in ('u100','glob_iou','near_iou','req_ok','req_tot','dual_tx')],[x['ms'] for x in rows if x['active']]
    st,led=a.empty(g),{}
    scores=[];ms=[];actions=[]
    for t,(H,G,post) in enumerate(a.slots(g)):
        tic=time.perf_counter_ns()
        if not t:f2.encode(model,g)
        active=any(o['base'][l]>o['base'][d.get(k,0)] and o['rel']>0 for s,d in zip(g,st[0]) for k,o in s['o'].items() for l in (1,2) if l>d.get(k,0))
        act=w=k=None
        if active:
            x=j.h.observe(g,st,H,t)
            if x is not None:
                logits=net(x[None])[0]
                vals,ids=logits.topk(1 if v=='OMA' else 5)
                rank=ids[vals>-1e8].tolist()
                if rank:act,w,k=choose(g,st,H,post,t,v,rank)
        a.wire(g,act)
        if active:ms.append((time.perf_counter_ns()-tic)/1e6)
        st,led,r=a.apply(st,led,act,v,w,G,t)
        assert not r.get('sent_c',0)
        if k is not None:
            users={item[0] for _,items,_ in act[1] for item in items}
            assert users==set(labels[k][:2]) and (v=='N' or k<5)
        actions.append(-1 if k is None else k)
        if not t:tab=j.reference(g)
        vals=[a.ref.score_std_and_near15(s,d) for s,d in zip(g,st[0])]
        near=[z for _,z in vals if z is not None]
        scores.append([j.utility(tab,st[0]),np.mean([u for u,_ in vals]),np.mean(near) if near else np.nan])
    req,_=qs.requests(g)
    return [*(100*np.nanmean(scores,0)).tolist(),sum(st[0][r['car']].get(r['obj'],0)>=1 for r in req),len(req),sum(k>=5 for k in actions),actions],ms

def report(tag,rows):
    result={}
    for v in names:
        rs=[r for r in rows if r[0]==v]
        z=np.array([r[3][:6] for r in rs])
        assert np.isfinite(z).all()
        m=np.percentile([x for r in rs for x in r[4]],[50,95])
        result[v]=dict(U=z[:,0].mean(),glob=z[:,1].mean(),near=z[:,2].mean(),delivery=100*z[:,3].sum()/z[:,4].sum(),two=int(z[:,5].sum()),ms=m.tolist(),seeds=[np.mean([r[3][0] for r in rs if r[1]==s]) for s in range(6)])
    scenes=sorted({r[2] for r in rows})
    assert len(scenes)==(21 if tag=='dev' else 37)
    for v in names[:-1]:
        delta=[]
        for sc in scenes:
            def vals(k):
                vs=[r[3][:3] for r in rows if r[0]==k and r[2]==sc]
                assert len(vs)==30
                return np.mean(vs,0)
            delta.append(vals(names[-1])-vals(v))
        d=np.array(delta)
        mu=d.mean(0);half=student.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d))
        result[v]['RSMA_minus']=[mu.tolist(),(mu-half).tolist(),(mu+half).tolist(),(d>1e-12).sum(0).tolist(),(d< -1e-12).sum(0).tolist()]
    print(tag,result,flush=True)
    dv.save(D/(tag+'.json'),result)

def evaluate(tag):
    assert tag in ('dev','confirm')
    nets={};manifest={}
    for kind,s,path in dv.paths():
        if kind!='pair_v2':continue
        for v in names:
            if v in fixed.ARMS:
                p=path if v=='full_nofb' else (a.OUT/'joint_dev6' if s else j.OUT)/f'pair_sdma_s{s}.pt'
                assert dv.digest(p)==dv.read(a.OUT/'joint_dev6/manifest.json')[p.name]
                net=dv.network(p)
            else:
                p=D/f'pair_{v}_s{s}.pt'
                assert dv.digest(p)==dv.read(D/f'{v}{s}.json')['hash']
                net=Policy(v);net.load_state_dict(torch.load(p,weights_only=True))
            nets[v,s]=net.eval()
            manifest[p.name]=dv.digest(p)
    if tag=='dev':
        model,groups=dv.dev()
        dv.save(D/'weights.json',manifest)
    else:
        assert (D/'dev.json').exists() and dv.read(D/'weights.json')==manifest
        for v in names[2:]:
            ref=dv.read(a.OUT/'joint_dev6/summary.json')['arms'][v]['overall']
            dev=dv.read(D/'dev.json')[v]
            for k,b in zip(['U','glob','near'],['u100','glob_iou','near_iou']):
                assert abs(dev[k]-ref[b])<1e-9
        from .unified_final37 import load_unified_holdout37
        model,_,groups,ids=load_unified_holdout37()
        assert not set(ids)&set(j.h.TRAIN)
    for v in names:run(copy.deepcopy(groups[0]),model,nets[v,0],v)
    rows=[]
    for s in range(6):
        path=D/f'{tag}{s}.json.gz'
        if path.exists():
            with gzip.open(path,'rt') as fp:rows+=json.load(fp)
            continue
        batch={}
        if tag=='confirm':
            with gzip.open(a.OUT/'joint37'/f'round0_seed{s}.json.gz','rt') as fp:old=json.load(fp)
        for rnd in range(1 if tag=='dev' else 3):
            for i,g in enumerate(groups):
                off=(s+i+rnd)%4
                for v in names[off:]+names[:off]:
                    val,ms=run(copy.deepcopy(g),model,nets[v,s],v)
                    if tag=='confirm' and v in fixed.ARMS:
                        r=old[v][i]['metrics']
                        assert (r['scene'],r['frame'])==(g[0]['sc'],g[0]['fr'])
                        np.testing.assert_allclose(val,[r[k] for k in ('u100','glob_iou','near_iou','req_ok','req_tot','dual_tx')],atol=1e-9,rtol=0)
                    if rnd:
                        assert batch[i,v][3]==val
                        batch[i,v][4]+=ms
                    else:
                        batch[i,v]=[v,s,int(g[0]['sc']),val,ms,int(g[0]['fr'])]
                assert len({batch[i,v][3][4] for v in names})==1
        with gzip.open(path.with_suffix('.tmp'),'wt') as fp:json.dump(list(batch.values()),fp,allow_nan=False)
        path.with_suffix('.tmp').rename(path)
        rows+=list(batch.values())
        print(tag,s,flush=True)
    report(tag,rows)

if __name__=='__main__':
    l,n,p=dv.single()
    with l,n,p:
        assert a.ar.phy.PT==j.EXPECTED_PT and a.ar.N==j.EXPECTED_NOISE
        evaluate(sys.argv[1])
