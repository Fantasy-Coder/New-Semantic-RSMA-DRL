import gzip,json,math,csv
from pathlib import Path
from statistics import mean
root=Path(__file__).parents[1]/'audit'
out=root/'protection10_speed'
out.mkdir(exist_ok=True)
def load(i):
    r={}
    for x in json.load(gzip.open(root/'protection10_dev'/f'round{i}.json.gz'))['records']:
        e=x['ep']
        x['done']=[v['first_done_t'] for v in e['req_events']]
        r.setdefault((e['sc'],e['seed']),{})[x['policy']]=x
    assert len(r)==126
    for g in r.values():
        assert g['late']['actions'][0]==g['slack']['actions'][0]
        assert len({tuple(zip(x['ep']['req_cars'],x['ep']['objects'])) for x in g.values()})==1
    return list(r.values())
R=list(map(load,range(5)))
def timing(x,s,f):
    return [1+c*(f if j==0 else 1)/s for j,c in enumerate(x['ep']['slot_ms'])]
def trace(g,p,s,f):
    x=g[p]
    elapsed=0
    last=-1
    for j in range(5):
        if elapsed+1>10:break
        if p=='slack':
            pending=any(t>=j for t in x['done'])
            want=j==4 or (pending and j>0 and 10-elapsed<6.1874)
            if want!=x['flags'][j][0]:
                y=g['late']
                if not want and y['actions'][:j]==x['actions'][:j]:
                    x=y
                else:
                    # No measured action for this prefix and guard. Retain only known completions.
                    return sum(t<=last for t in x['done']),len(x['done']),None,1
        elapsed+=timing(x,s,f)[j]
        if elapsed>10:break
        last=j
    n=sum(t<=last for t in x['done'])
    return n,n,x['ep']['u_by_t'][last] if last>=0 else 0,0
def evaluate(r,p,s,f):
    v=list(zip(*(trace(g,p,s,f) for g in r)))
    return sum(v[0]),sum(v[1]),None if sum(v[3]) else mean(v[2]),sum(v[3])
def threshold(r,p):
    vals=[];rem=[]
    for g in r:
        x=g[p];c=x['ep']['slot_ms']
        for t in x['done']:
            vals.append(sum(c[:t+1])/(9-t))
            rem.append((10-t-1-sum(c[1:t+1]))/c[0])
    assert len(vals)==1740
    return sorted(vals)[1722],1-sorted(rem)[17]
for p in ['early','slack']:
    print(p,[threshold(r,p) for r in R])
    for r in R:
        v=evaluate(r,p,1,1)
        assert v[3]==0
rows=[]
for p in ['early','slack']:
    for kind,vs in [('speed',[i/100 for i in range(100,1001)]),('first_saved',[i/100 for i in range(101)])]:
        part=[]
        for v in vs:
            z=[evaluate(r,p,v if kind=='speed' else 1,1 if kind=='speed' else 1-v) for r in R]
            part.append([v,min(x[0] for x in z),min(x[1] for x in z),sum(x[3] for x in z)])
            for i,x in enumerate(z):rows.append([p,kind,v,i+1,*x])
        print(p,kind,'first possible/certain',*[next((x for x in part if x[j]>=1723),None) for j in (2,1)])
        print([x for x in part if x[0] in [0,.4,.6,1,1.4,1.5,2,3,4,5,6,8,10]])
with (out/'bounds.csv').open('w',newline='') as fp:
    w=csv.writer(fp);w.writerow('policy mode value round min_ok max_ok exact_deadline_U unknown_paths'.split());w.writerows(rows)
