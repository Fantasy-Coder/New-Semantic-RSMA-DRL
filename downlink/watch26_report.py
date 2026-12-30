from .watch13 import ROOT13,w,np,a,patch
D=a.OUT/'watch26'
out={};scores={}
for i,d in enumerate([a.OUT/'watch12',ROOT13/'1',ROOT13/'2',D/'3',D/'4',D/'5']):
    rounds=[w.read(d/f'round{j}.json') for j in range(3)]
    ref=w.read(d/'summary.json')
    for tag in ('Common','RSMA','bc','pair','local'):
        k=tag if tag in ('Common','RSMA') else tag+str(i)
        v=rounds[0][k]
        assert len(w.sig(v))==525 and all(w.sig(v)==w.sig(r[k]) for r in rounds)
        m=w.metrics(sum([r[k] for r in rounds],[]))
        assert np.allclose(m,ref[k])
        def both(key,r):
            return all(r['stats'].get(key+'_'+s,0)>0 for s in 'cp')
        assert all(both('sent',r)==(r['mode']=='M') for r in v)
        rec=dict(metrics=m,rx_both=sum(both('rx',r) for r in v),same=sum(r['stats'].get('cross_same',0) for r in v),fallback=sum(r['fallback'] for r in v),active=sum(r['active'] for r in v),eff=[sum(r[s] for r in v) for s in 'cp'])
        out.setdefault(tag,[]).append(rec)
        scores.setdefault(tag,[]).append([100*np.mean([r['driving'] for r in v if r['sc']==sc]) for sc in sorted({r['sc'] for r in v})])
        if tag=='local':
            rec['pass']=bool(m[0]>=ref['Common'][0] and m[4]>=52.5 and 10<=m[6]<=90)
            print(i,rec)
for tag in scores:
    print(tag,np.round(np.mean([r['metrics'] for r in out[tag]],0),5))
    if tag!='local':
        out['vs'+tag]=w.interval(np.array(scores['local'])-scores[tag])
        print(out['vs'+tag])
with patch.object(w,'OUT',D):
    if not (D/'combined.json').exists():w.save('combined.json',out)
    else:assert w.read(D/'combined.json')==out

