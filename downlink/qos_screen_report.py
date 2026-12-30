"""Summarise frozen events only. Never feed receiver evidence back to any method."""
import json
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean, median

D=Path(__file__).parent/'audit/qos_screen'
def pct(values):
    return round(100*mean(values),3) if len(values) else None

def report():
    frames=json.loads((D/'events.json').read_text())
    data=defaultdict(list)
    pairs=[r for f in frames for r in f['requests']]
    active=[f for f in frames if f['requests']]
    info=dict(scenes=len(frames),vehicles=sum(f['vehicles'] for f in frames),
              with_demand=sum(len(set(r['car'] for r in f['requests'])) for f in frames),
              pairs=len(pairs),near_now=sum(r['distance']<=15 for r in pairs),
              no_local=sum(r['local_points']==0 for r in pairs),
              excluded=sum(not r['eligible'] for r in pairs),
              nonempty=len(active),median_frame_bits=median(f['common']['union_bits'] for f in active),
              median_c_cap=median(f['common']['scheduled_cap'] for f in active),
              predicted_fit=sum(f['common']['scheduled_cap']>=f['common']['union_bits'] for f in active),
              fits=sum(f['common']['fits'] for f in active))
    assert len({f['scene'] for f in frames})==21
    for f in frames:
        for row in f['replay']:
            for r,e in zip(f['requests'],row['events'],strict=True):
                data[row['method']].append(dict(**r,**e,sc=f['scene'],seed=row['seed'],fits=f['common']['fits']))
    def metrics(z):
        cars=defaultdict(list)
        for r in z:cars[r['sc'],r['seed'],r['car']].append(r)
        times=[r['first'] for r in z if r['first'] is not None]
        def delivered(r,t):return r['first'] is not None and r['first']<=t
        curves=[]
        for t in range(1,6):
            car_rates=[mean(delivered(r,t) for r in v) for v in cars.values()]
            curves.append(dict(slot=t,delivery=pct([delivered(r,t) for r in z]),
                car_all=pct([v==1 for v in car_rates]),car_zero=pct([v==0 for v in car_rates]),
                car_mean=pct(car_rates),miss=sum(not delivered(r,t) for r in z)))
        return dict(n=len(z),cars=len(cars),status=dict(Counter(r['status'] for r in z)),curve=curves,
                    conditional_mean_slot=round(mean(times),3) if times else None,
                    serial_by_5_10=[pct([r['serial_ms']!=None and r['serial_ms']<=t for r in z]) for t in (5,10)],
                    missed_on_fit_s1=len(set((r['sc'],r['seed']) for r in z if r['fits'] and not delivered(r,1))),
                    missed_on_fit_s5=len(set((r['sc'],r['seed']) for r in z if r['fits'] and not delivered(r,5))))
    out={'population':info,'methods':{},'pair_vs':{}}
    lines=[str(info),'rates in %, per request or vehicle. counts pooled across seeds. miss: excluded / unscheduled / lost / partial']
    for k,z in sorted(data.items()):
        seeds=sorted(set(r['seed'] for r in z))
        assert len(z)==len(seeds)*len(pairs)
        result=out['methods'][k]=dict(seeds={i:metrics([r for r in z if r['seed']==i]) for i in seeds})
        for v,w in [('all',z),('absent',[r for r in z if not r['local_points']]),('observed',[r for r in z if r['local_points']])]:
            m=result[v]=metrics(w)
            c=m['curve'];end=c[-1]
            miss=[m['status'].get(a,0) for a in ['excluded','unscheduled','lost','partial']]
            assert sum(miss)==end['miss']
            lines.append(f"{k} {v} n={len(w)} bySlot={[a['delivery'] for a in c]} carAll/zero/mean@5={end['car_all']}/{end['car_zero']}/{end['car_mean']} miss={miss} serial5/10={m['serial_by_5_10']} fitButMiss1/5={m['missed_on_fit_s1']}/{m['missed_on_fit_s5']}")
    for k,z in data.items():
        if k=='pair_v2_K5r':continue
        det=z[0]['seed']==-1
        base={(r['sc'],r['seed'],r['car'],r['obj']):r['first'] or 6 for r in z}
        a=[(r['first'] or 6,base[r['sc'],-1 if det else r['seed'],r['car'],r['obj']]) for r in data['pair_v2_K5r']]
        diff=[[sum(i<=t<j for i,j in a),sum(j<=t<i for i,j in a)] for t in range(1,6)]
        out['pair_vs'][k]=diff
        lines.append('pair_v2_K5r vs '+k+' [only pair, only other] by deadline, same 6x requests '+str(diff))
    for name,value in [('summary.json',json.dumps(out,indent=2,allow_nan=False)),('report.txt','\n'.join(lines)+'\n')]:
        p=D/name
        if p.exists():assert p.read_text()==value
        else:p.write_text(value)
    print(*lines,sep='\n')
if __name__=='__main__':report()
