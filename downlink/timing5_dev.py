import ctypes as c, gzip,json,hashlib,pickle,time,gc,subprocess
from unittest.mock import patch
import psutil,numpy as np
from . import urllc_joint_dev6 as u
d,a=u.d,u.a
out=a.OUT/'timing5_dev'
k=c.windll.kernel32
buf=c.create_string_buffer(65536)
size=c.c_ulong()
assert k.GetSystemCpuSetInformation(buf,len(buf),c.byref(size),None,0)
cores={}
i=0
while i<size.value:
    b=buf.raw[i:i+32]
    cores[b[14]]=b[18]
    i+=int.from_bytes(b[:4],'little')
cpu=2
assert cores[cpu]==max(cores.values())>min(cores.values())
proc=psutil.Process()
proc.cpu_affinity([cpu])
pd=c.windll.pdh
qh=c.c_void_p()
assert not pd.PdhOpenQueryW(None,0,c.byref(qh))
counters=[]
for label in ['% Processor Performance','% Processor Time','Processor Frequency']:
    ch=c.c_void_p()
    err=pd.PdhAddEnglishCounterW(qh,fr'\Processor Information(0,{cpu})\{label}',0,c.byref(ch))
    counters.append(None if err else ch)
class Value(c.Structure):
    _fields_=[('status',c.c_ulong),('value',c.c_double)]
def sample():
    pd.PdhCollectQueryData(qh)
    vals=[]
    for ch in counters:
        v=Value()
        vals.append(v.value if ch and not pd.PdhGetFormattedCounterValue(ch,512,None,c.byref(v)) and v.status<2 else None)
    cyc=c.c_ulonglong()
    k.QueryThreadCycleTime(c.c_void_p(-2),c.byref(cyc))
    return dict(t=time.perf_counter(),thread=time.thread_time(),cycles=cyc.value,core=k.GetCurrentProcessorNumber(),perf_load_mhz=vals,
        rss=proc.memory_info().rss,load=psutil.cpu_percent(),ac=psutil.sensors_battery().power_plugged,gc=[x['collections'] for x in gc.get_stats()])
def main():
    assert a.ar.phy.PT==a.PT and a.ar.N==a.NOISE and a.RES==1e-4
    model,gs=d.dev()
    assert len(gs)==105
    old=json.load(gzip.open(u.OUT/'raw.json.gz'))
    def key(e):return e['sc'],e['fr'],e['method'],e['seed']
    ref={key(e):e for e,_ in old['episodes'] if e['arm']=='FF'}
    assert len(ref)==840
    jobs=[('Common','Common',None,-1,1,0),('heur95','heur95',None,-1,5,1)]
    for kind,s,p in d.paths():
        if kind=='pair_v2':
            assert d.digest(p)==old['hashes'][f'pair_v2_{s}']
            jobs.append(('K5r',kind,d.network(p),s,5,1))
    assert len(jobs)==8
    for g in gs:a.encode(model,g)
    cases=[(g,a.slots(g)) for g in gs]
    rng=np.random.default_rng(202701)
    logs=[]
    start=time.perf_counter()
    print('warmup',sample(),flush=True)
    j=0
    while time.perf_counter()-start<30:
        u.replay(model,*cases[j%105],jobs[j%8],'FF')
        j+=1
        if j%40==0:logs.append(sample())
    print('ready',j,sample(),flush=True)
    base={}
    original=u.eq.episode_lexico_fast
    def capture(*args):
        receive=a.apply
        def wrapped(st,ledger,act,pol,w,G,t):
            actions.append(hashlib.sha256(pickle.dumps((act,w),5)).hexdigest())
            return receive(st,ledger,act,pol,w,G,t)
        with patch.object(a,'apply',wrapped):return original(*args)
    with patch.object(u.eq,'episode_lexico_fast',capture):
        for rep in range(5):
            records=[]
            monitor=[sample()]
            for i in rng.permutation(105):
                for ix in rng.permutation(8):
                    actions=[]
                    ep=u.replay(model,*cases[i],jobs[ix],'FF')
                    ms=ep.pop('slot_ms')
                    idx=key(ep)
                    assert ep==ref[idx],idx
                    assert len(actions)==5 and base.setdefault(idx,actions)==actions
                    records.append([idx,ms,actions])
                if len(records)%40==0:monitor.append(sample())
            assert len(set(tuple(r[0]) for r in records))==840
            with gzip.open(out/f'round{rep}.json.gz','xt') as fp:
                json.dump(dict(records=records,monitor=monitor,warmup=logs if not rep else [],cores=cores,hashes=old['hashes']),fp,default=lambda x:x.item())
            print(rep,monitor[-1],{m:np.percentile([v for idx,ms,_ in records if idx[2]==m for v in ms if v>0],[50,95]).round(3) for m in ['Common','heur95','K5r']},flush=True)
if __name__=='__main__':
    l,n,p=d.single()
    with l,n,p:main()
