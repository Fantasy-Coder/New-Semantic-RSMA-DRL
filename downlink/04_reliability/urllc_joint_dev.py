"""Run python -B -m downlink.urllc_joint_dev in an isolated process."""
import gzip
import json
from unittest.mock import patch
import numpy as np
from . import dev6 as d, stage25_equiv_audit as eq, fbl_reval_dev as f
from .deadline3_report import load, measure
from .qos_requests import requests

a = d.a
OUT = a.OUT / 'urllc_joint_dev'
ARMS = ['SS','SF','FF']


def replay(model, g, slots, job, arm):
    req = requests(g)[0]
    events = {(r['car'], r['obj']): dict(first_done_t=None, attempted_in_t=[],
              decode_fail_in_t=[], partial_in_t=[]) for r in req}
    assert len(events) == len(req)
    checks = []
    select, make = a.select, eq.q.make_lexico_selector

    def caps(cs):
        return f.fbl_cap_cands(cs, len(g)) if arm == 'FF' else cs

    def normal(group, state, pol, cs):
        # Includes both odds-refinement candidates.
        return select(group, state, pol, caps(cs))

    def factory(*args):
        lex = make(*args)
        return lambda group, state, cs, *rest: lex(group, state, caps(cs), *rest)

    def receive(st, ledger, act, pol, w, G, t):
        if act is None:
            checks.append([0]*4)
            return st, ledger, {}
        packets = act[1]
        c = packets[0][0]
        users = {item[0] for _, items, _ in packets for item in items}
        private = {items[0][0]: size for size, items, common in packets if size and not common}
        n = int(c > 0)*len(users) + len(private)
        rate = a.ar.rates(G[None], w[None], a.RES)[0, 0]
        if arm != 'SS':
            rate = f.fbl_transform(rate, n)
        checks.append([sum(c <= rate[u,0] for u in users) if c else 0, n-len(private),
                       sum(c <= rate[u,0] and b <= rate[u,1] for u,b in private.items()),len(private)])
        after, led, info = a.ref.step_rsma_ledger(st, packets, rate, ledger, t)
        for size, items, common in packets:
            for u,k,j,take,left in items:
                rec = events.get((u,k))
                if rec is None or rec['first_done_t'] is not None:
                    continue
                rec['attempted_in_t'].append(t)
                if c > rate[u,0] or (not common and size > rate[u,1]):
                    rec['decode_fail_in_t'].append(t)
                elif take < left:
                    rec['partial_in_t'].append(t)
        for (u,k),rec in events.items():
            if rec['first_done_t'] is None and after[0][u].get(k,0):
                assert t in rec['attempted_in_t']
                rec['first_done_t'] = t
        return after, led, info

    with patch.object(a,'select',normal), patch.object(eq.q,'make_lexico_selector',factory), patch.object(a,'apply',receive):
        rows = eq.episode_lexico_fast(g,slots,model,*job[1:],set(events),'lexico_s5')
    assert len(rows)==len(checks)==5
    local = [a.ref.score_std_and_near15(s,{}) for s in g]
    return dict(sc=g[0]['sc'],fr=g[0]['fr'],method=job[0],arm=arm,checks=checks,
                req_cars=[u for u,k in events],objects=[k for u,k in events],req_events=list(events.values()),
                u_empty=0.,g_empty=100*np.mean([x for x,y in local]),
                n_empty=100*np.mean([y for x,y in local if y is not None]),
                u_by_t=[r[5] for r in rows],g_by_t=[r[6] for r in rows],n_by_t=[r[7] for r in rows],
                slot_ms=[r[8] for r in rows],slot_rx=[r[10:16] for r in rows])


def main():
    assert not (OUT/'raw.json.gz').exists()
    assert a.ar.phy.PT == a.PT and a.ar.N == a.NOISE and a.RES == 1e-4
    model, groups = d.dev()
    groups = [g for g in groups if g[0]['fr']==50]
    assert len(groups)==21
    path = next(p for kind,i,p in d.paths() if kind=='pair_v2' and i==0)
    sha = d.digest(path)
    assert sha == d.read(d.D/'manifest.json')['weights'][path.relative_to(a.OUT).as_posix()]
    jobs = [('Common','Common',None,-1,1,0),('heur95','heur95',None,-1,5,1),
            ('K5r','pair_v2',d.network(path),0,5,1)]
    old = {(e['sc'],e['method']):e for e in load('events.json.gz')
           if e['fr']==50 and e['seed'] in (-1,0)}
    for g in groups:
        a.encode(model,g)
    cases = [(g,a.slots(g)) for g in groups]
    tasks = [(i,j,arm) for i in range(21) for j in range(3) for arm in ARMS]
    for job in jobs:
        for arm in ARMS:
            replay(model,*cases[0],job,arm)
    rng = np.random.default_rng(202630)
    data = {}
    for rep in range(3):
        for ix in rng.permutation(len(tasks)):
            i,j,arm = tasks[ix]
            ep = replay(model,*cases[i],jobs[j],arm)
            ms = ep.pop('slot_ms')
            if arm=='SS':
                ref = old[ep['sc'],ep['method']]
                for key in ['u_by_t','slot_rx','objects','req_cars']:
                    assert ep[key]==ref[key], (ep['sc'],key)
                assert [r['first_done_t'] for r in ep['req_events']]==[r['first_done_t'] for r in ref['req_events']]
            if rep==0:
                data[ix] = (ep,[])
            else:
                assert data[ix][0]==ep
            data[ix][1].append(ms)
        print('verified round',rep,flush=True)
    with gzip.open(OUT/'raw.json.gz','xt',encoding='utf8') as fp:
        json.dump(dict(sha=sha,episodes=list(data.values())),fp,default=lambda v:v.item(),allow_nan=False)


if __name__=='__main__':
    l,n,p=d.single()
    with l,n,p:
        main()
