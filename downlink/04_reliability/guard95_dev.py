"""Single pre-specified percentile contrast; no changes to the original replay."""
import ctypes as c
import time,json,gzip
import numpy as np
import psutil
from unittest.mock import patch
from . import protection10_dev as p
from .protection10_dev import a,d,u,load,run_case
OUT=a.OUT/'guard95_dev'
ARMS=(*p.ARMS,'joint95')
original=p.trigger

def trigger(policy,t,spent):
    if policy!='joint95':
        return original(policy,t,spent)
    return bool(t==4 or 10-spent<bounds[t])

def calibrate():
    x=np.array([ms for i in range(5) for (_,fr,m,_),ms,_ in
                load(a.OUT/f'timing5_dev/round{i}.json.gz')['records']
                if m=='K5r' and fr in (10,30,70,90)])
    assert x.shape==(2520,5)
    return np.percentile(x[:,:-1]+x[:,1:],95,axis=0)+2

def main():
    assert a.ar.phy.PT == a.PT and a.ar.N == a.NOISE and a.RES == 1e-4
    assert not list(OUT.glob('round*.gz'))
    proc = psutil.Process()
    proc.cpu_affinity([2])
    assert c.windll.kernel32.GetCurrentProcessorNumber() == 2
    assert psutil.sensors_battery().power_plugged
    assert trigger('slack', 0, 0) is False
    assert trigger('slack', 1, 5) and not trigger('slack', 1, 3)
    old = load(u.OUT / 'raw.json.gz')
    ref = {(e['sc'], e['seed']): e for e, _ in old['episodes']
           if e['fr'] == 50 and e['method'] == 'K5r' and e['arm'] == 'FF'}
    expected = {(sc, s): h for (sc, fr, name, s), _, h in
                load(a.OUT / 'timing5_dev/round0.json.gz')['records']
                if fr == 50 and name == 'K5r'}
    assert len(ref) == len(expected) == 126
    model, gs = d.dev()
    gs = [g for g in gs if g[0]['fr'] == 50]
    assert len(gs) == 21
    for g in gs:
        a.encode(model, g)
    cases = [(g, a.slots(g)) for g in gs]
    jobs = {}
    for kind, seed, path in d.paths():
        if kind == 'pair_v2':
            assert d.digest(path) == old['hashes'][f'pair_v2_{seed}']
            jobs[seed] = ('K5r', kind, d.network(path), seed, 5, 1)
    assert set(jobs) == set(range(6))
    start = time.perf_counter()
    j = 0
    while time.perf_counter() - start < 30:
        run_case(model, cases[(j // 3) % 21], jobs[j % 6], ARMS[j % 3])
        j += 1
    print('Warmup complete', j, flush=True)
    rng = np.random.default_rng(20270102)
    fixed = {}
    for rep in range(5):
        records = []
        for b in rng.permutation(126):
            i, seed = divmod(int(b), 6)
            for policy in rng.permutation(ARMS).tolist():
                ep, flags, actions = run_case(model, cases[i], jobs[seed], policy)
                key = ep['sc'], seed
                orig = ref[key]
                assert ep['req_cars'] == orig['req_cars'] and ep['objects'] == orig['objects']
                if policy == 'late':
                    assert {k:v for k,v in ep.items() if k != 'slot_ms'} == orig
                    assert actions == expected[key]
                if policy in ('early','late'):
                    assert fixed.setdefault((policy, key), actions) == actions
                elif policy=='slack':
                    assert actions[0] == expected[key][0]
                records.append(dict(policy=policy, ep=ep, flags=flags, actions=actions))
        assert len({(x['policy'], x['ep']['sc'], x['ep']['seed']) for x in records}) == 504
        assert c.windll.kernel32.GetCurrentProcessorNumber() == 2
        with gzip.open(OUT / f'round{rep}.json.gz','xt',encoding='utf8') as fp:
            json.dump(dict(bounds=bounds.tolist(),records=records, hashes=old['hashes'],
                           ac=psutil.sensors_battery().power_plugged), fp,
                      default=lambda v:v.item(), allow_nan=False)
        print('Verified', rep+1, 'of 5', flush=True)


    return model,cases,jobs,expected

if __name__=='__main__':
    bounds=calibrate()
    print(bounds,flush=True)
    l,n,w=d.single()
    with l,n,w,patch.object(p,'trigger',trigger):
        main()
