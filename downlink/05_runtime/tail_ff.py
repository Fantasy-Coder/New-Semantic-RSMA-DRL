"""DEV instrumentation. Run python -B -m downlink.tail_ff"""
import gc,time,inspect,gzip,json,ctypes as c
from unittest.mock import patch
import numpy as np
from . import two_stage_dev as p,timing5_dev as mon
a,d=p.a,p.d
out=a.OUT/'tail_ff'
cycles=c.c_ulonglong()
marks=[]
events=[]
def mark(label):
    assert mon.k.QueryThreadCycleTime(c.c_void_p(-2),c.byref(cycles))
    marks.append((label,time.perf_counter_ns(),time.thread_time_ns(),cycles.value))
def callback(phase,info):
    events.append((phase,time.perf_counter_ns(),info['generation']))
def profiled():
    s=inspect.getsource(p.episode_lexico_fast)
    for label,token in [('start','start = clock()'),('encode','base_active = any('),('gate','h, var, S = post('),('common','if not fast:'),('network','if props:'),('beams',"act = step_select(g, st, 'CPM', cs)"),('pack','if act:'),('refine','a.wire(g, act)'),('wire','ms = (clock()')]:
        indent=' '* (8 if label in ('start','encode','refine','wire') else 12)
        target='\n'+indent+token
        assert target in s
        s=s.replace(target,'\n'+indent+f'mark("{label}")'+target)
    env=dict(vars(p),mark=mark)
    exec(s,env)
    return env['episode_lexico_fast']
def setup():
    assert a.ar.phy.PT==a.PT and a.ar.N==a.NOISE and a.RES==1e-4
    old=p.load(p.OUT/'seed0.json.gz')
    ref={(x['ep']['sc'],x['ep']['fr'],x['policy']):x for x in old['records']}
    path=next(path for k,i,path in d.paths() if k=='pair_v2' and i==0)
    assert d.digest(path)==old['sha256']
    model,gs=d.dev()
    for g in gs:a.encode(model,g)
    return model,[(g,a.slots(g)) for g in gs],('K5r','pair_v2',d.network(path),0,5,1),ref
def main():
    assert not list(out.glob('round*.gz'))
    model,cases,job,ref=setup()
    rng=np.random.default_rng(20270104)
    gc.callbacks.append(callback)
    with patch.object(p,'episode_lexico_fast',profiled()):
        def run(i):
            marks.clear();events.clear()
            e,_,h=p.run_case(model,cases[i],job,'early')
            key=e['sc'],e['fr'],'early'
            ms=e.pop('slot_ms')
            assert e==ref[key]['ep'] and h==ref[key]['actions']
            assert sum(m[0]=='start' for m in marks)==5
            return [key[:2],ms,marks.copy(),events.copy()]
        t=time.perf_counter();i=0
        while time.perf_counter()-t<20:
            run(i%105);i+=1
        for r in range(5):
            data=[];logs=[mon.sample()]
            for i in rng.permutation(105):
                data.append(run(i))
                if len(data)%15==0:logs.append(mon.sample())
            with gzip.open(out/f'round{r}.json.gz','xt',encoding='utf8') as f:
                json.dump(dict(data=data,logs=logs),f,default=lambda x:x.item())
            print(r,len(data),flush=True)
if __name__=='__main__':
    x,y,z=d.single()
    with x,y,z:main()
