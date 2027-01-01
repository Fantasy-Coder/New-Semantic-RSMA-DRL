"""First joint crossover as CPU cost falls. Sweep all slot-completion thresholds."""
from .deadline3_report import load,D,d,np,collections
def curve(es,b):
    events=collections.defaultdict(lambda:[0,0.])
    nr=sum(len(e['req_events']) for e in es)
    for e in es:
        cnt=collections.Counter(x['first_done_t'] for x in e['req_events'])
        prev=e['u_empty']
        for t,(ms,u) in enumerate(zip(np.cumsum(e['slot_ms']),e['u_by_t'])):
            s=min(1.,(b-t-1)/ms) if ms else 1.
            events[s][0]+=cnt[t]/nr
            events[s][1]+=(u-prev)/len(es)
            prev=u
    return events
def cross(x,h,sync):
    target=np.array(h[1.])
    y=np.zeros(2)
    for s in sorted(set(x)|set(h),reverse=True):
        if s in x:y+=x[s]
        if sync and s<1 and s in h:target+=h[s]
        if (y+1e-10>=target).all():return float(s)
    return None
def main():
    e={(r['i'],r['j']):r for r in load('events.json.gz')}
    g=collections.defaultdict(list)
    for rep in range(3):
        for i,j,x in load(f'round{rep}.json.gz'):
            r=e[i,j]
            for n in (0,r['n_veh']):g[n,r['method']].append(dict(r,slot_ms=x))
    res={}
    for n in [0,2,3,4,5]:
        for b in [5,10,20,50]:
            h=curve(g[n,'heur95'],b)
            for k in ['K2r','K5r']:
                x=curve(g[n,k],b)
                v=[cross(x,h,s) for s in (False,True)]
                res[f'{n}/{b}/{k}']=v
                if not n:print(b,k,v)
    d.save(D/'cross.json',res)
if __name__=='__main__':main()
