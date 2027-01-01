"""Per-seed and paired development summaries. No simulator or trained model calls."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

D=Path(__file__).parents[1]/'audit/dev6'
def metrics(x):
    z=x[x[:,8]>0]
    times={}
    for n in (0,3,4,5):
        a=z if not n else z[z[:,16]==n]
        times[str(n)]=[len(a),*np.percentile(a[:,8],[50,95])]
    both=(x[:,10:12].min(1)>0)
    rx=(x[:,14:16].min(1)>0)
    assert not (rx & ~both).any()
    return dict(u=x[:,5].mean(),global_iou=x[:,6].mean(),near=x[:,7].mean(),
                n=len(x),dual=int(both.sum()),dual_rx=int(rx.sum()),private=x[:,13].sum()/x[:,12:14].sum(),
                changed=int(x[:,9].sum()),sent=x[:,10:12].sum(0).tolist(),effective=x[:,12:14].sum(0).tolist(),
                times=times,slots=[x[x[:,4]==i,5].mean() for i in range(5)])

def compare(d):
    h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    w=int(sum(d>1e-9));l=int(sum(d<-1e-9))
    return dict(delta=d.mean(),ci=[d.mean()-h,d.mean()+h],wtl=[w,len(d)-w-l,l],by_scene=d.tolist())

def report():
    R={k:np.asarray(v) for k,v in json.loads((D/'rows.json').read_text()).items()}
    ids=sorted(set(R['Common'][:,0].astype(int).tolist()))
    assert len(ids)==21
    out=dict(scenes=ids,summary={},contrasts={});sc={}
    common=R['Common'][:,5].mean()
    lines=['method seed U*100 global% near% dualTx dualRx n private% active_P50/P95_ms sanity']
    for k,x in sorted(R.items()):
        r=out['summary'][k]=dict(all=metrics(x),seeds={})
        seeds=sorted(set(x[:,2].astype(int).tolist()))
        assert seeds== (list(range(6)) if k.startswith(('pair','bc')) else [-1])
        assert len(x)==len({tuple(row[:5]) for row in x})==len(seeds)*525
        sc[k]=np.asarray([[x[(x[:,2]==i)&(x[:,0]==s),5].mean() for s in ids] for i in seeds])
        for i in seeds:
            z=x[x[:,2]==i];assert len(z)==525
            m=r['seeds'][str(i)]=metrics(z)
            if i>=0:
                m['gate']=bool(m['dual']>=.10*len(z) and .1<=m['private']<=.9 and m['u']>=common)
        for i,m in [('all',r['all']),*r['seeds'].items()]:
            if i=='-1':continue
            _,p,q=m['times']['0']
            lines.append(f"{k} {i} {m['u']:.6f} {m['global_iou']:.4f} {m['near']:.4f} {m['dual']} {m['dual_rx']} {m['n']} {100*m['private']:.3f} {p:.3f}/{q:.3f} {m.get('gate','-')}")
    for k in ('pair_v2_K5r','pair_v2_K2r','bc_K5r'):
        for b in ['Common','RSMA','heur95_K5r','bc_K5r' if '5' in k else 'bc_K2r','pair_v2_K2r']:
            if b==k or k=='bc_K5r' and b=='pair_v2_K2r':continue
            d=sc[k]-sc[b]
            c=compare(d.mean(0));c['by_seed']=d.mean(1).tolist()
            out['contrasts'][k+'-'+b]=c
            lines.append(f"{k}-{b} {c['delta']:+.6f} [{c['ci'][0]:+.6f},{c['ci'][1]:+.6f}] {c['wtl']} seeds {np.round(c['by_seed'],5).tolist()}")
    for k,r in out['summary'].items():
        a=r['all']['times']
        lines.append(k+' 3/4/5 cars active ms P50/P95 '+ ' '.join(f'{p:.3f}/{q:.3f}(n={n})' for n,p,q in [a[str(i)] for i in (3,4,5)]))
    for name,data in [('summary.json',json.dumps(out,indent=2,allow_nan=False)),('report.txt','\n'.join(lines)+'\n')]:
        p=D/name
        if p.exists():assert p.read_text()==data
        else:p.write_text(data)
    print(*lines,sep='\n')
if __name__=='__main__':report()
