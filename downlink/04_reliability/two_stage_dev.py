"""DEV only. Independent seed workers, sequential slots."""
import gzip
import hashlib
import json
import pickle
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

import torch

from . import urllc_joint_dev6 as u
from .stage25_equiv_audit import (
    a, clock, f2, learned_topk_batched, q, reference, utility,
)

d = u.d
OUT = a.OUT / 'two_stage_dev'
ARMS = ('late','early','fast_common','fast_heur')

def trigger(policy,t,spent):
    return t == 4 or policy != 'late'

# Local copy of stage25_equiv_audit.episode_lexico_fast, leaving the frozen
# code untouched. The external replay still installs FF on select and apply.

@torch.inference_mode()
def episode_lexico_fast(g, slots, model, kind, net, seed, K, arm, crit_set, arm_name, policy, flags):
    spent = 0.0
    st = a.empty(g)
    led = {}
    tab = None
    rows = []
    fix_gate = arm_name in ('slack1_override_fixed', 'lexico_s5')
    use_lex = (arm_name == 'lexico_s5')
    orig_select_rsma = a.ref.select_rsma_action
    orig_builder = a.ref.build_orders_v2
    ov_builder = q.make_override_builder(orig_builder, crit_set)
    lex_select = q.make_lexico_selector(orig_select_rsma, crit_set, ov_builder)
    n_veh = len(g)

    def count_crit_done(act, done):
        if not act:
            return 0
        s = set()
        for _, items, _ in act[1]:
            for u, k, j, take, left in items:
                if j == 1 and (u, k) in crit_set and done[u].get(k, 0) == 0 and take == left:
                    s.add((u, k))
        return len(s)

    for t, (H, G, post) in enumerate(slots):
        start = clock()
        if not t:
            f2.encode(model, g)
        base_active = any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0])
            for k, o in s['o'].items()
            for j in (1, 2)
            if j > d.get(k, 0)
        )
        crit_undeliv = (
            trigger(policy, t, spent)
            and any(
                d.get(k, 0) == 0
                for u, (s, d) in enumerate(zip(g, st[0]))
                for k in s['o']
                if (u, k) in crit_set
            )
        )
        protect = use_lex and (t == 4 or crit_undeliv)
        active = base_active or (fix_gate and crit_undeliv)
        fast = crit_undeliv and policy.startswith('fast_')
        inferred = False
        act = w = None
        change = 0

        def step_select(grp, state, pol, cs):
            if protect:
                return lex_select(grp, state, cs, pol, (1, 2), 'nofb_rel')
            return a.select(grp, state, pol, cs)

        if active and kind == 'RSMA':
            cs, ws = a.fast(g, H, post, t, 'CPM', legacy8=False)
            act = step_select(g, st, 'CPM', cs)
            if act:
                w = ws[act[2]].copy()
        elif active:
            h, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
            c, w = q.eval_common_cand(h, var, S)
            cs = [c]
            ws = [w]
            ps = [None]
            if not fast:
                x = q.obs_fn(g, st, H, t)
                inferred = x is not None
                props = (
                    [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in learned_topk_batched(net, x[None], K)]
                    if x is not None
                    else []
                )
            else:
                props = q.heuristic_topk(g, st, H, K) if policy == 'fast_heur' else []
            if props:
                beams = a.ar.beams(h, var, np.stack([r[0] for r in props]), True)
                caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
                for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
                    cs.append((m, ids, cap, len(ws)))
                    ws.append(wi)
                    ps.append(p)
            act = step_select(g, st, 'CPM', cs)
            if act:
                ix = act[2]
                w = ws[ix]
                if arm and act[3][-1] == 'M':
                    if protect:
                        c0 = count_crit_done(act, st[0])
                        act_r, w_r, ch_r = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
                        if count_crit_done(act_r, st[0]) >= c0:
                            act, w, change = act_r, w_r, ch_r
                    else:
                        act, w, change = q.refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
        a.wire(g, act)
        ms = (clock() - start) / 1e6
        flags.append((protect, crit_undeliv, fast, inferred))
        spent += (ms if active else 0.0) + 1.0
        st, led, r = a.apply(st, led, act, 'CPM', w, G, t)
        if tab is None:
            tab = reference(g)
        scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
        rows.append([
            g[0]['sc'], g[0]['fr'], seed, arm, t,
            100.0 * utility(tab, st[0]),
            100.0 * np.mean([u for u, _ in scores]),
            100.0 * np.mean([v for _, v in scores if v is not None]),
            ms if active else 0.0,
            change,
            *[r.get(k, 0) for k in ('sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p')],
            n_veh,
        ])
    return rows


def run_case(model, case, job, policy):
    flags, actions = [], []
    def invoke(*args):
        receive = a.apply
        def trace(st, led, act, pol, w, G, t):
            # This is after the end of the timed path.
            actions.append(hashlib.sha256(pickle.dumps((act, w), 5)).hexdigest())
            return receive(st, led, act, pol, w, G, t)
        with patch.object(a, 'apply', trace):
            return episode_lexico_fast(*args, policy, flags)
    with patch.object(u.eq, 'episode_lexico_fast', invoke):
        ep = u.replay(model, *case, job, 'FF')
    assert len(flags) == len(actions) == 5
    spent = 0
    for t, ((on, pending, fast, inferred), ms) in enumerate(zip(flags, ep['slot_ms'])):
        missing = any(r['first_done_t'] is None or r['first_done_t'] >= t
                      for r in ep['req_events'])
        assert pending == (trigger(policy, t, spent) and missing)
        assert fast == (missing and policy.startswith('fast_'))
        assert not (fast and inferred)
        if fast and policy=='fast_common':
            assert ep['slot_rx'][t][1]==0
        assert on == (t == 4 or pending)
        spent += ms + 1
    return ep, flags, actions


def load(path):
    with gzip.open(path) as fp:
        return json.load(fp)



def worker(seed):
    ctx,n,p=d.single()
    with ctx,n,p:
        assert a.ar.phy.PT==a.PT and a.ar.N==a.NOISE and a.RES==1e-4
        old=load(u.OUT/'raw.json.gz')
        ref={(e['sc'],e['fr']):e for e,_ in old['episodes'] if e['method']=='K5r' and e['arm']=='FF' and e['seed']==seed}
        hashes={(sc,fr):h for (sc,fr,name,i),_,h in load(a.OUT/'timing5_dev/round0.json.gz')['records'] if name=='K5r' and i==seed}
        early={x['ep']['sc']:x['actions'] for x in load(a.OUT/'protection10_dev/round0.json.gz')['records'] if x['policy']=='early' and x['ep']['seed']==seed}
        assert len(ref)==len(hashes)==105 and len(early)==21
        path=next(path for k,i,path in d.paths() if k=='pair_v2' and i==seed)
        digest=d.digest(path)
        assert digest==old['hashes'][f'pair_v2_{seed}']
        job=('K5r','pair_v2',d.network(path),seed,5,1)
        model,gs=d.dev()
        rows=[]
        for g in gs:
            a.encode(model,g)
            case=g,a.slots(g)
            key=g[0]['sc'],g[0]['fr']
            for policy in ARMS:
                ep,flags,actions=run_case(model,case,job,policy)
                del ep['slot_ms']
                assert all(ep[k]==ref[key][k] for k in ('objects','req_cars'))
                if policy=='late':
                    assert actions==hashes[key] and ep==ref[key]
                if policy=='early' and key[1]==50:
                    assert actions==early[key[0]]
                rows.append(dict(policy=policy,ep=ep,flags=flags,actions=actions))
        with gzip.open(OUT/f'seed{seed}.json.gz','xt',encoding='utf8') as f:
            json.dump(dict(records=rows,sha256=digest),f,default=lambda x:x.item(),allow_nan=False)
        print('verified',seed,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,choices=[1,2],default=1)
    workers=cli.parse_args().workers
    assert not list(OUT.glob('seed*.gz'))
    if workers==1:
        for seed in range(6):
            worker(seed)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker,range(6)))
