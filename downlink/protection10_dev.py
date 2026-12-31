"""Isolated DEV frame-50 FF replay. Only vary when the existing priority rule runs."""
import ctypes as c
import gzip
import hashlib
import json
import pickle
import time
from unittest.mock import patch

import numpy as np
import psutil
import torch

from . import urllc_joint_dev6 as u
from .stage25_equiv_audit import (
    a, clock, f2, learned_topk_batched, q, reference, utility,
)

d = u.d
OUT = a.OUT / 'protection10_dev'
ARMS = ('late', 'early', 'slack')
FIRST, NEXT = 3.7715, 2.0937  # timing5_dev, pooled active P50 in ms


def trigger(policy, t, spent):
    if t == 4 or policy == 'early':
        return True
    if policy == 'late':
        return False
    assert policy == 'slack'
    return 10 - spent < (FIRST if t == 0 else NEXT) + NEXT + 2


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
            if net is not None:
                x = q.obs_fn(g, st, H, t)
                props = (
                    [(*q.power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in learned_topk_batched(net, x[None], K)]
                    if x is not None
                    else []
                )
            else:
                props = q.heuristic_topk(g, st, H, K) if kind == 'heur95' else []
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
        flags.append((protect, crit_undeliv))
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
    for t, ((on, pending), ms) in enumerate(zip(flags, ep['slot_ms'])):
        missing = any(r['first_done_t'] is None or r['first_done_t'] >= t
                      for r in ep['req_events'])
        assert pending == (trigger(policy, t, spent) and missing)
        assert on == (t == 4 or pending)
        spent += ms + 1
    return ep, flags, actions


def load(path):
    with gzip.open(path) as fp:
        return json.load(fp)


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
                if policy != 'slack':
                    assert fixed.setdefault((policy, key), actions) == actions
                else:
                    assert actions[0] == expected[key][0]
                records.append(dict(policy=policy, ep=ep, flags=flags, actions=actions))
        assert len({(x['policy'], x['ep']['sc'], x['ep']['seed']) for x in records}) == 378
        assert c.windll.kernel32.GetCurrentProcessorNumber() == 2
        with gzip.open(OUT / f'round{rep}.json.gz','xt',encoding='utf8') as fp:
            json.dump(dict(records=records, hashes=old['hashes'],
                           ac=psutil.sensors_battery().power_plugged), fp,
                      default=lambda v:v.item(), allow_nan=False)
        print('Verified', rep+1, 'of 5', flush=True)


if __name__ == '__main__':
    with_context, noise, power = d.single()
    with with_context, noise, power:
        main()
