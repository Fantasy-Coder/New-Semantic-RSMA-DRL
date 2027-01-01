"""Read only development FF event and timing logs. No simulator imports."""
import csv,gzip,json,math
from pathlib import Path
import numpy as np
root=Path(__file__).parents[1]/'audit'
out=root/'deadline_speed_dev'
out.mkdir(exist_ok=True)
def load(p):
    with gzip.open(p) as h:return json.load(h)
ref={(e['sc'],e['fr'],e['method'],e['seed']):e for e,_ in load(root/'urllc_joint_dev6/raw.json.gz')['episodes'] if e['arm']=='FF'}
assert len(ref)==840
old=json.loads((root/'timing5_dev/summary.json').read_text())
rows=[];limits=[];base={}
for i in range(5):
    rr=load(root/f'timing5_dev/round{i}.json.gz')['records']
    assert len(rr)==840 and {tuple(k) for k,_,_ in rr}==set(ref)
    for k,ms,h in rr:assert base.setdefault(tuple(k),h)==h
    for m in old:
        data=[(ref[tuple(k)],ms) for k,ms,_ in rr if k[2]==m]
        x=np.array([ms for e,ms in data])
        assert x.shape==(630 if m=='K5r' else 105,5) and (x>=0).all()
        a,t=np.array([(j,r['first_done_t'] if r['first_done_t']!=None else 5) for j,(e,_) in enumerate(data) for r in e['req_events']]).T
        n=len(t);need=(99*n+99)//100
        assert n==(8604 if m=='K5r' else 1434)
        idx=t<5
        air=t[idx]+1
        cost=x.cumsum(1)[a[idx],t[idx]]
        def order(v):return float(np.sort(v)[need-1])
        beta=order((10-air)/cost * -1)*-1
        cap=-order(-(10-air)/air)
        assert (air+cost*beta<=10+1e-10).sum()>=need and (air+cost*(beta+1e-8)<=10).sum()<need
        limits.append(dict(method=m,round=i+1,requests=n,need=need,missing=n-len(air),by_slot=np.bincount(t,minlength=6).tolist(),fixed_ms=cap,beta=beta,speedup=1/beta,deadline99=order(air+cost),p50_scaled=np.median(x[x>0])*beta,first_scaled=np.median(x[:,0])*beta))
        metrics=[np.array([[e[z+'_empty'],*e[z+'_by_t']] for e,_ in data]) for z in ['u','g','n']]
        for kind,values in [('fixed_ms',[0,.25,.5,1,1.25,1.5,2,3]),('speedup',[1,1.4,1.5,2,2.5,3,3.5,4,4.45,5,6,8])]:
            for v in values:
                elapsed=np.cumsum(1+(x/v if kind=='speedup' else np.full_like(x,v)),axis=1)
                for j,b in enumerate([5,10,20,50]):
                    count=(elapsed<=b).sum(1)
                    ok=int((t<count[a]).sum())
                    if kind=='speedup' and v==1:assert abs(100*ok/n-old[m]['rows'][i][3+j])<1e-8
                    rows.append([m,i+1,kind,v,b,n,ok,100*ok/n,100*(n-ok)/n,*[z[np.arange(len(x)),count].mean() for z in metrics]])
with (out/'curves.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('method round scenario value budget_ms n success delivered_pct violation_pct deadline_100U global_pct near_pct'.split());w.writerows(rows)
(out/'limits.json').write_text(json.dumps(limits,indent=2))
for m in old:
    z=[r for r in limits if r['method']==m]
    print(m,z[0]['by_slot'],z[0]['fixed_ms'])
    for k in ['speedup','deadline99','p50_scaled','first_scaled']:print(k,np.round([r[k] for r in z],4))
    for v in [1,1.4,2,2.5,3,3.5,4,4.45,5,6,8]:
        y=[r[7] for r in rows if r[0]==m and r[2]=='speedup' and r[3]==v and r[4]==10]
        print(v,np.round([min(y),np.mean(y),max(y)],3))

