"""Dev seed 0 only. python -B -m downlink.joint_ablation_p1_fix"""
import collections, copy, json, gzip
from unittest.mock import patch
import numpy as np
import torch
from . import joint_ablation_p1 as j
from .joint_ablation_p1 import (dv, a, q, qs, f2, power, reference, utility,
    utility_lvl4, ref_full_lvl4, observe_lvl4, select_variant, learned_topk_masked)
from .evaluate import full

OUT = j.OUT.parent / 'joint_ablation_p1_fix'
POINT = 'full_lvl4'
ARMS = {'full_nofb': ('CPM',(0,1,2)), POINT: ('CPM',(0,1,2)),
        'switch': ('CP',(0,1)), 'sdma': ('P',(1,))}

def encode_points(g, model):
    # Same RSU geometric predictors as the graded method, no graded payload.
    import cv2
    cache, obs, X, motion = {}, [], [], []
    for s in g:
        for k,o in s['o'].items():
            if k not in cache:
                raw=o['raw']
                p=raw.astype('f')
                w,h=cv2.minAreaRect(p)[1]
                hull=np.rint(cv2.convexHull(p).reshape(-1,2)*20).astype('>i2')
                cache[k]=(full(k,raw),raw.mean(0),[len(raw),round(w*100)/100,
                    round(h*100)/100,len(set(map(tuple,hull.tolist())))])
            b,pos,f=cache[k]
            o['bytes']={4:b}
            o['c']={4:8*len(b)}
            X.append(f+[np.linalg.norm(pos-s['xy']),np.linalg.norm(pos)])
            obs.append(o)
            motion.append(o['motion'])
    if not obs: return
    X=np.asarray(X,np.float32)
    d,v=np.asarray(motion).transpose(1,0,2)
    t=np.clip(-(d*v).sum(1)/np.maximum((v*v).sum(1),1e-9),0,2)
    rel=np.maximum(0,1-np.linalg.norm(d+t[:,None]*v,axis=1)/30)
    Y=np.zeros((len(X),model.n_outputs_))
    for tree in model.estimators_: Y+=tree.predict(X,check_input=False)
    for o,y,r in zip(obs,Y/len(model.estimators_),rel):
        o['base']={0:0.,4:float(y[3])}
        o['rel']=float(r)

def refine(g,st,h,var,S,p,ids,act,w,variant):
    if variant != POINT:
        return q.refine(g,st,h,var,S,p,ids,act,w)
    ratios=np.tile(p,(2,1))
    ratios[:,0]*=[.5,2.]
    ratios/=ratios.sum(1,keepdims=True)
    W=a.ar.beams(h,var,ratios,True)
    R=np.partition(a.ar.rates(S,W,a.RES),2,axis=0)[2]
    alt=select_variant(g,st,'CPM',[('M',ids,R[i],i) for i in range(2)],variant)
    if alt and alt[0]>act[0]: return alt,W[alt[2]],1
    return act,w,0

def snapshot(act,w,st,led):
    packets=[] if act is None else act[1]
    levels=[int(item[2]) for _,items,_ in packets for item in items]
    power=[] if act is None else ((abs(w)**2).sum(0)/a.PT).tolist()
    return dict(mode=act[3][-1] if act else 'idle', levels=levels,
        users=[i for i,x in enumerate(power[1:]) if x>0], power=power,
        packets=repr(packets),done=repr(st[0]),parts=repr(st[1]),ledger=repr(led))

def replay(trace, dev_gs, model_frozen, model_4out, net, variant, pol, allowed_modes, K=5, do_refine=True, reconcile_frozen=None):
    """Evaluate one arm on all 105 dev snapshots (seed 0) with full metrics & strict assertions."""
    include_common = (0 in allowed_modes)
    req_ok = req_tot = 0
    u_all = []; g_all = []; n_all = []; ms_active = []
    mode_cnt = collections.Counter()
    dual_tx = dual_rx = common_tx = 0
    ref_trig = ref_chg = 0
    cand_counts = []
    max_du = 0.0
    bit_mismatch = 0

    for g in dev_gs:
        sc_id = int(g[0]['sc']); fr_id = int(g[0]['fr']); n_veh = len(g)
        slots = a.slots(g)
        st = a.empty(g)
        led = {}
        for t, (H, G, post) in enumerate(slots):
            t0 = q.clock()
            if t == 0:
                if variant == POINT: encode_points(g, model_4out)
                else: f2.encode(model_frozen,g)
            active = any(
                o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
                for s, d in zip(g, st[0])
                for k, o in s['o'].items()
                for j in ((4,) if variant == 'full_lvl4' else (1, 2))
                if j > d.get(k, 0)
            )
            act = w = None
            is_obs = False
            chg_i = 0
            if active:
                h_ch, var, S = post(g, H, 0.02, np.random.default_rng(a.seed(g, t)))
                x = observe_lvl4(g, st, H, t) if variant == 'full_lvl4' else q.obs_fn(g, st, H, t)
                if x is not None:
                    is_obs = True
                    cs = []; ws = []; ps = []
                    if include_common:
                        c_com, w_com = q.eval_common_cand(h_ch, var, S)
                        cs.append(c_com); ws.append(w_com); ps.append(None)
                    tk = learned_topk_masked(net, x[None], K, allowed_modes)
                    props = [(*power(j, z, n_veh), 'M' if j > 31 else 'P') for j, z in tk]
                    if props:
                        beams = a.ar.beams(h_ch, var, np.stack([r[0] for r in props]), True)
                        caps = np.partition(a.ar.rates(S, beams, a.RES), 2, axis=0)[2]
                        for (p, ids, m), wi, cap in zip(props, beams, caps, strict=True):
                            if variant in ('switch', 'sdma'):
                                assert m == 'P'
                            cs.append((m, ids, cap, len(ws)))
                            ws.append(wi)
                            ps.append(p)
                    cand_counts.append(len(cs))
                    act = select_variant(g, st, pol, cs, variant) if cs else None
                    if act:
                        ix = act[2]; w = ws[ix]
                        if do_refine and act[3][-1] == 'M':
                            assert variant not in ('switch', 'sdma')
                            ref_trig += 1
                            act, w, chg_i = refine(g, st, h_ch, var, S, ps[ix], cs[ix][1], act, w, variant)
                            ref_chg += int(chg_i)
                elif include_common:
                    c_com, w_com = q.eval_common_cand(h_ch, var, S)
                    act = select_variant(g, st, pol, [c_com], variant)
                    if act:
                        w = w_com
            a.wire(g,act)
            ms = (q.clock() - t0) / 1e6
            if active:
                ms_active.append(ms)
            st, led, r = a.apply(st, led, act, pol, w, G, t)
            if not t: tab = ref_full_lvl4(g) if variant == POINT else reference(g)
            row=snapshot(act,w,st,led)
            if variant == POINT:
                assert set(row['levels']) <= {4}
                assert all(lvl == 4 for d in st[0] for lvl in d.values())
                assert all(key[1]==4 for d in st[1] for key in d)
            trace.append(dict(row,scene=int(sc_id),frame=int(fr_id),t=t,ms=ms,active=bool(active)))
            mode_cnt[act[3][-1] if act else 'IDLE'] += 1
            sc_b, sp_b = r.get('sent_c', 0), r.get('sent_p', 0)
            rc_b, rp_b = r.get('rx_c', 0), r.get('rx_p', 0)
            if sc_b > 0:
                common_tx += 1
            if min(sc_b, sp_b) > 0:
                dual_tx += 1
            if min(rc_b, rp_b) > 0:
                dual_rx += 1
            u_slot = 100.0 * (utility_lvl4(tab, st[0]) if variant == 'full_lvl4' else utility(tab, st[0]))
            scores = [a.ref.score_std_and_near15(s, d) for s, d in zip(g, st[0])]
            u_all.append(u_slot)
            g_all.append(100.0 * float(np.mean([u for u, _ in scores])))
            nv = [v for _, v in scores if v is not None]
            if nv:
                n_all.append(100.0 * float(np.mean(nv)))
            if reconcile_frozen is not None:
                fr = reconcile_frozen[(sc_id, fr_id, 0, 1, t)]
                du = abs(u_slot - fr[5])
                if du > max_du:
                    max_du = du
                if (du >= 1e-10 or int(chg_i) != int(fr[9])
                        or int(sc_b) != int(fr[10]) or int(sp_b) != int(fr[11])
                        or int(r.get('eff_c', 0)) != int(fr[12]) or int(r.get('eff_p', 0)) != int(fr[13])
                        or int(rc_b) != int(fr[14]) or int(rp_b) != int(fr[15])):
                    bit_mismatch += 1
                    raise AssertionError(f'Reconciliation failed at ({sc_id},{fr_id},t={t}): du={du}, bits=({sc_b},{sp_b}) vs {fr[10:12]}')

        # 5-slot critical semantic delivery rate (exact 3-30m & CPA<=15m definition as qos_screen.requests)
        if variant == 'full_lvl4':
            for u_i, s_i in enumerate(g):
                for k_i, o_i in s_i['o'].items():
                    d_v, v_v = np.asarray(o_i['motion'], dtype=float)
                    dist_i = float(np.linalg.norm(d_v))
                    tcpa_i = float(np.clip(-d_v.dot(v_v) / max(float(v_v.dot(v_v)), 1e-9), 0, 2))
                    gap_i = float(np.linalg.norm(d_v + tcpa_i * v_v))
                    if 3 <= dist_i <= 30 and gap_i <= 15:
                        req_tot += 1
                        if st[0][u_i].get(k_i, 0) >= 1:
                            req_ok += 1
        else:
            reqs, _ = qs.requests(g)
            for r_item in reqs:
                req_tot += 1
                if st[0][r_item['car']].get(r_item['obj'], 0) >= 1:
                    req_ok += 1

    if variant == 'switch':
        assert dual_tx == 0 and mode_cnt.get('M', 0) == 0 and ref_trig == 0, f'Switch violation: dual_tx={dual_tx}, M={mode_cnt}'
    if variant == 'sdma':
        assert common_tx == 0 and mode_cnt.get('C', 0) == 0 and mode_cnt.get('M', 0) == 0 and ref_trig == 0, f'SDMA violation: common_tx={common_tx}, modes={mode_cnt}'

    return dict(
        u100=float(np.mean(u_all)),
        glob_iou=float(np.mean(g_all)),
        near_iou=float(np.mean(n_all)),
        req_ok=int(req_ok),
        req_tot=int(req_tot),
        req_pct=float(100.0 * req_ok / max(req_tot, 1)),
        p50_ms=float(np.percentile(ms_active, 50)) if ms_active else 0.0,
        p95_ms=float(np.percentile(ms_active, 95)) if ms_active else 0.0,
        dual_tx=int(dual_tx),
        dual_rx=int(dual_rx),
        common_tx=int(common_tx),
        modes={k: int(v) for k, v in mode_cnt.items()},
        mean_cands=float(np.mean(cand_counts)) if cand_counts else 0.0,
        min_cands=int(min(cand_counts)) if cand_counts else 0,
        max_cands=int(max(cand_counts)) if cand_counts else 0,
        ref_trig=int(ref_trig),
        ref_chg=int(ref_chg),
        reconcile_max_du=float(max_du) if reconcile_frozen is not None else None,
        reconcile_bit_mismatches=int(bit_mismatch) if reconcile_frozen is not None else None,
    )


def compare(old,new):
    assert len(old)==len(new)==525
    for x,y in zip(old,new):
        for key in ('mode','packets','users','done','parts','ledger','levels'):
            assert x[key]==y[key],(key,x,y)
        np.testing.assert_allclose(x['power'],y['power'],atol=1e-10,rtol=0)

def save(name,rows):
    with gzip.open(OUT/(name+'.json.gz'),'wt',encoding='utf8') as f:
        json.dump(rows,f)

def run():
    assert a.ar.phy.PT==j.EXPECTED_PT and a.ar.N==j.EXPECTED_NOISE
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'summary.json').exists()
    model,gs=dv.dev()
    m4=j.fit_level4_predictor()
    baseline=dv.read(j.OUT/'summary.json')['results']
    frozen={(int(r[0]),int(r[1]),0,1,int(r[4])):r for r in
        dv.read(dv.D/'rows.json')['pair_v2_K5r'] if r[2]==0 and r[3]==1}
    paths={v:j.OUT/f'pair_{v}_s0.pt' for v in ARMS}
    paths['full_nofb']=next(p for k,i,p in dv.paths() if k=='pair_v2' and i==0)
    assert dv.digest(paths['full_nofb'])==dv.read(dv.D/'manifest.json')['weights'][paths['full_nofb'].relative_to(a.OUT).as_posix()]
    nets={v:dv.network(p) for v,p in paths.items()}
    out=dict(weights={v:dv.digest(p) for v,p in paths.items()},results={})
    refs={}
    apply=a.apply
    def capture(st,led,act,pol,w,G,t):
        result=apply(st,led,act,pol,w,G,t)
        rows.append(snapshot(act,w,*result[:2]))
        return result
    for v in [POINT,'full_nofb','switch','sdma']:
        rows=[]
        with patch.object(a,'apply',capture):
            old=j.eval_on_dev(copy.deepcopy(gs),model,m4,nets[v],v,*ARMS[v])
        key='full_frozen_s0' if v=='full_nofb' else v+'_retrain_s0'
        for k,val in baseline[key].items():
            if k not in ('p50_ms','p95_ms','reconcile_max_du','reconcile_bit_mismatches'):
                assert old[k]==val,(v,k,old[k],val)
        if v==POINT:
            for row,i in zip(rows,range(len(rows))):
                row.update(scene=int(gs[i//5][0]['sc']),frame=int(gs[i//5][0]['fr']),t=i%5)
            bad=[x for x in rows if set(x['levels'])-{4}]
            out.update(old_points=old,bad_slots=len(bad),bad_snaps=len({(x['scene'],x['frame']) for x in bad}),
                old_levels=dict(collections.Counter(l for x in rows for l in x['levels'])))
            save('legacy_points',rows)
            print('contamination',len(bad),out['old_levels'],flush=True)
            rows=[]
            # Independent replay through the original evaluator with only the selector corrected.
            with patch.object(a,'apply',capture),patch.object(a,'select',
                    lambda g,st,pol,cs: j.select_variant(g,st,pol,cs,POINT)):
                fixed=j.eval_on_dev(copy.deepcopy(gs),model,m4,nets[v],v,*ARMS[v])
            print('fixed',fixed,flush=True)
        refs[v]=rows
    timings={v:[] for v in ARMS}
    for rnd in range(3):
        groups={v:copy.deepcopy(gs) for v in ARMS}
        traces={v:[] for v in ARMS}
        for i in range(len(gs)):
            order=list(ARMS)
            ix=(i+rnd)%4
            for v in order[ix:]+order[:ix]:
                replay(traces[v],[groups[v][i]],model,m4,nets[v],v,*ARMS[v],
                       reconcile_frozen=frozen if v=='full_nofb' else None)
        for v,rows in traces.items():
            compare(refs[v],rows)
            timings[v].extend(x['ms'] for x in rows if x['active'])
            save(f'{v}_{rnd}',rows)
        print('round',rnd,flush=True)
    for v in ARMS:
        rows=[]
        res=replay(rows,copy.deepcopy(gs),model,m4,nets[v],v,*ARMS[v])
        compare(refs[v],rows)
        res['p50_ms'],res['p95_ms']=np.percentile(timings[v],[50,95]).tolist()
        out['results'][v]=res
        print(v,res['u100'],res['p50_ms'],res['p95_ms'])
    dv.save(OUT/'summary.json',out)

if __name__=='__main__':
    l,n,p=dv.single()
    with l,n,p: run()
