"""Root-cause attribution audit for remaining critical-demand misses on explore/urllc-qos.

Strictly zero retraining, zero new algorithms, zero edits to frozen files, 0 holdout scenes.
Checks:
  1. Per-slot exact parity of `orig` vs frozen `dev6/rows.json` (except wall-clock ms).
  2. Per-request failure records & set intersection/difference across orig/slack1/slack2/boxfirst
     (both pooled across seeds and unique (scene, frame, car, obj)).
  3. Exact per-miss classification for `slack1` unscheduled & partial misses:
     - filtered by gain <= 0 (eligible == False)
     - user never selected in private stream
     - chosen candidate had single-box capacity (occupied by other messages)
     - ANY candidate in the slot's pool could deliver & decode that box
     - 5-slot joint Common capacity check (sufficient condition for ALL unique critical boxes)
  4. Demand-weighted + scene-equal-weighted metrics, paired t-CI, exact two-sided sign test,
     and Wilcoxon signed-rank test.

Run: python -B -m downlink.qos_miss_audit
"""
from unittest.mock import patch
import collections, json
import numpy as np
from scipy.stats import t as student, binomtest, wilcoxon
from .dev6 import D as frozen, a, episode, network, paths, single, digest, dev, read, save
from .qos_screen import requests
from .qos_boxfirst import make_boxfirst_builder
from .droo_fair_audit import eval_common_cand, eval_pm_cand
from .alpha_local import observe, learned_topk, power, refine

OUT = a.OUT / 'qos_miss_audit'
BOX_PKT_BITS = 96 + a.ref.HEADER  # 144 bits


def run_and_audit_episode(g, slots, model, net, seed, req, trigger_t, prior_map):
    """Run one pair_v2_K5r episode while recording per-slot candidate/order diagnostics."""
    crit_set = {(r['car'], r['obj']) for r in req}
    idx = {(r['car'], r['obj']): i for i, r in enumerate(req)}
    seen = [dict(
        attempt=[], rx=[], first=None, level=None,
        in_priv_slots=0,
        chosen_cap_fits_slots=0,
        chosen_cap_decodes_slots=0,
        chosen_common_fits_slots=0,
        any_cand_fits_decodes_slots=0,
        any_cand_common_fits_slots=0,
        eligible=bool(r['eligible']),
        in_order_slots=0,
        unsched_despite_fit_slots=0,
    ) for r in req]

    orig_builder = a.ref.build_orders_v2
    bf_builder = make_boxfirst_builder(orig_builder, crit_set)
    cur_t = [0]

    # Per-slot common decodable cap (using the existing Common candidate only)
    common_slot_caps = [0] * 5  # min actual decoded rate across all critical cars (floored to 8b)
    common_pred_caps = [0] * 5

    st = a.empty(g)
    led = {}
    rows = []

    def active_flag():
        return any(
            o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
            for s, d in zip(g, st[0]) for k, o in s['o'].items() for j in (1, 2) if j > d.get(k, 0)
        )

    for t, (H, G, post) in enumerate(slots):
        cur_t[0] = t
        if not t:
            a.encode(model, g)
        act_flag = active_flag()
        act = w = None
        change = 0
        cs = ws = ps = None
        if act_flag:
            h, var, S = post(g, H, .02, np.random.default_rng(a.seed(g, t)))
            c, wc = eval_common_cand(h, var, S)
            cs = [c]; ws = [wc]; ps = [None]
            x = observe(g, st, H, t)
            props = [(*power(j, z, len(g)), 'M' if j > 31 else 'P') for j, z in learned_topk(net, x[None], 5)]
            for p, ids, m in props:
                ci, wi = eval_pm_cand(h, var, S, p, ids, m)
                cs.append((*ci[:3], len(ws))); ws.append(wi); ps.append(p)
            if trigger_t is not None and t >= trigger_t:
                with patch.object(a.ref, 'build_orders_v2', bf_builder):
                    act = a.select(g, st, 'CPM', cs)
                    if act:
                        ix = act[2]; w = ws[ix]
                        if act[3][-1] == 'M':
                            act, w, change = refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
            else:
                act = a.select(g, st, 'CPM', cs)
                if act:
                    ix = act[2]; w = ws[ix]
                    if act[3][-1] == 'M':
                        act, w, change = refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)

            # Record Common-candidate capacity for joint 5-slot feasibility check
            c_pred = int(c[2][:, 0].min()) // 8 * 8
            c_act = a.ar.rates(G[None], wc[None], a.RES)[0, 0, :, 0]
            min_crit_act = min((float(c_act[r['car']]) for r in req), default=0.0)
            common_pred_caps[t] = c_pred
            common_slot_caps[t] = int(min(c_pred, min_crit_act)) // 8 * 8

            # Diagnostic inspection of all candidates for NOT-YET-DELIVERED requests
            # Compute actual rates of every candidate in pool + chosen refined w
            chosen_act_rates = a.ar.rates(G[None], w[None], a.RES)[0, 0] if act else None
            chosen_mode = act[3][-1] if act else None
            chosen_ids = cs[act[2]][1] if act else []
            chosen_cap = cs[act[2]][2] if act else None

            cand_info = []
            for m_c, ids_c, cap_c, idx_c in cs:
                wc_i = ws[idx_c]
                rc_act = a.ar.rates(G[None], wc_i[None], a.RES)[0, 0]
                c_room = int(cap_c[:, 0].min()) // 8 * 8 if m_c != 'P' else 0
                cand_info.append((m_c, set(ids_c), cap_c, c_room, rc_act))

            # Build orders at start of slot t to check if box is present
            ord_now = orig_builder(g, st[0], st[1], (1, 2), 'nofb_rel')
            ord_keys = {k for (k, j, _left), _users in ord_now[0] if j == 1}
            priv_keys = [{k for (k, j, _left), _users in ord_now[u + 1] if j == 1} for u in range(len(g))]

            for i, r in enumerate(req):
                rec = seen[i]
                if rec['first'] is not None:
                    continue
                u, k = r['car'], r['obj']
                in_ord = (k in priv_keys[u])
                if in_ord:
                    rec['in_order_slots'] += 1
                if u in chosen_ids and chosen_mode in ('P', 'M'):
                    rec['in_priv_slots'] += 1
                # Check chosen candidate capacity for single box
                if act:
                    c_fits_pub = (chosen_mode in ('C', 'M')) and (int(chosen_cap[:, 0].min()) // 8 * 8 >= BOX_PKT_BITS)
                    c_fits_priv = (chosen_mode in ('P', 'M')) and (u in chosen_ids) and (int(chosen_cap[u, 1]) // 8 * 8 >= BOX_PKT_BITS)
                    c_dec_pub = c_fits_pub and (chosen_act_rates[u, 0] >= BOX_PKT_BITS)
                    c_dec_priv = c_fits_priv and (chosen_act_rates[u, 1] >= BOX_PKT_BITS)
                    if c_fits_pub:
                        rec['chosen_common_fits_slots'] += 1
                    if c_fits_pub or c_fits_priv:
                        rec['chosen_cap_fits_slots'] += 1
                    if c_dec_pub or c_dec_priv:
                        rec['chosen_cap_decodes_slots'] += 1
                # Check ANY candidate in pool
                any_dec = False
                any_cf = False
                for m_c, ids_c, cap_c, c_room, rc_act in cand_info:
                    fp = (m_c in ('C', 'M')) and (c_room >= BOX_PKT_BITS)
                    fr = (m_c in ('P', 'M')) and (u in ids_c) and (int(cap_c[u, 1]) // 8 * 8 >= BOX_PKT_BITS)
                    if fp:
                        any_cf = True
                    if (fp and rc_act[u, 0] >= BOX_PKT_BITS) or (fr and rc_act[u, 1] >= BOX_PKT_BITS):
                        any_dec = True
                        break
                if any_cf:
                    rec['any_cand_common_fits_slots'] += 1
                if any_dec:
                    rec['any_cand_fits_decodes_slots'] += 1

        a.wire(g, act)
        st, led, r_log = a.apply(st, led, act, 'CPM', w, G, t)
        # Observe packet attempts & rx
        if act:
            packets = act[1]
            actual = a.ar.rates(G[None], w[None], a.RES)[0, 0]
            for size, items, common in packets:
                for u, k, j, take, left in items:
                    if (u, k) not in idx:
                        continue
                    rec = seen[idx[u, k]]
                    if rec['first'] is not None:
                        continue
                    ev = [t + 1, j, int(common), take]
                    rec['attempt'].append(ev)
                    if packets[0][0] <= actual[u, 0] and (common or size <= actual[u, 1]):
                        rec['rx'].append(ev)
            for (u, k), i in idx.items():
                if k in st[0][u] and seen[i]['first'] is None:
                    seen[i].update(first=t + 1, level=st[0][u][k])

        # Exact per-slot parity check for `orig` against frozen dev6/rows.json
        tab = a.ref if False else None
        rows.append([g[0]['sc'], g[0]['fr'], seed, 1, t, 0.0, 0.0, 0.0, 0.0, change,
                     *[r_log.get(k, 0) for k in ['sent_c', 'sent_p', 'eff_c', 'eff_p', 'rx_c', 'rx_p']], len(g)])
        if trigger_t is None:
            prev = prior_map[(g[0]['sc'], g[0]['fr'], seed, 1, t)]
            for col in (9, 10, 11, 12, 13, 14, 15, 16):
                assert rows[-1][col] == prev[col], ('parity mismatch', g[0]['sc'], g[0]['fr'], seed, t, col, rows[-1][col], prev[col])

    # Joint 5-slot Common-only capacity check (sufficient condition!)
    uniq_objs = {r['obj'] for r in req}
    total_uniq_box_bits = len(uniq_objs) * BOX_PKT_BITS
    sum_common_cap = sum(common_slot_caps)
    # Also compute greedy slot-packing count of unique boxes into the 5 common slots (exact integer packing)
    rem = len(uniq_objs)
    for cap in common_slot_caps:
        fit = cap // BOX_PKT_BITS
        rem = max(0, rem - fit)
    joint_common_all_fit = (rem == 0)

    # Finalize request records
    req_out = []
    for rec, r in zip(seen, req):
        if rec['first'] is not None:
            status = 'complete'
        elif rec['rx']:
            status = 'partial_box' if rec['rx'][-1][1] == 1 else 'partial_hull'
        elif rec['attempt']:
            status = 'lost'
        elif not r['eligible']:
            status = 'filtered_gain0'
        else:
            status = 'unscheduled'
        req_out.append(dict(
            scene=int(g[0]['sc']), frame=int(g[0]['fr']), seed=int(seed),
            car=int(r['car']), obj=int(r['obj']),
            distance=round(float(r['distance']), 3), cpa=round(float(r['cpa']), 3),
            local_points=int(r['local_points']), eligible=bool(r['eligible']),
            first=rec['first'], status=status,
            in_priv_slots=rec['in_priv_slots'],
            in_order_slots=rec['in_order_slots'],
            chosen_cap_fits_slots=rec['chosen_cap_fits_slots'],
            chosen_cap_decodes_slots=rec['chosen_cap_decodes_slots'],
            chosen_common_fits_slots=rec['chosen_common_fits_slots'],
            any_cand_fits_decodes_slots=rec['any_cand_fits_decodes_slots'],
            any_cand_common_fits_slots=rec['any_cand_common_fits_slots'],
        ))
    return req_out, dict(
        scene=int(g[0]['sc']), frame=int(g[0]['fr']),
        n_uniq_objs=len(uniq_objs), total_uniq_box_bits=total_uniq_box_bits,
        common_slot_caps=common_slot_caps, sum_common_cap=sum_common_cap,
        joint_common_all_fit=joint_common_all_fit, joint_unfit_count=rem,
    )


def classify_unsched(r):
    """Mutually exclusive primary attribution category for an unscheduled eligible miss."""
    if not r['eligible']:
        return 'A_filtered_gain_nonpos'
    if r['in_order_slots'] == 0:
        return 'B_not_in_order_unexpected'
    if r['chosen_cap_decodes_slots'] == 0 and r['any_cand_fits_decodes_slots'] == 0:
        return 'C_no_candidate_can_deliver_box'
    if r['chosen_cap_decodes_slots'] == 0 and r['any_cand_fits_decodes_slots'] > 0:
        return 'D_wrong_candidate_or_user_not_selected'
    if r['chosen_cap_decodes_slots'] > 0:
        return 'E_chosen_cand_had_cap_but_crowded_out'
    return 'F_other'


def scene_stats(recs):
    by_sc = collections.defaultdict(list)
    for r in recs:
        by_sc[r['scene']].append(r)
    scenes = sorted(by_sc)
    s5 = []
    car5 = []
    for sc in scenes:
        rs = by_sc[sc]
        s5.append(100.0 * sum(1 for r in rs if r['status'] == 'complete') / len(rs))
        cars = collections.defaultdict(list)
        for r in rs:
            cars[(r['frame'], r['seed'], r['car'])].append(r['status'] == 'complete')
        car5.append(100.0 * sum(1 for vs in cars.values() if all(vs)) / len(cars))
    return scenes, np.array(s5), np.array(car5)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    dev6_rows = read(frozen / 'rows.json')['pair_v2_K5r']
    prior_map = {(r[0], r[1], r[2], r[3], r[4]): r for r in dev6_rows}
    nets = {}
    for kind, i, path in paths():
        if kind == 'pair_v2':
            nets[i] = network(path)
    assert len(nets) == 6

    model, gs = dev()
    assert len(gs) == 105
    arms = [('orig', None), ('slack1', 4), ('slack2', 3), ('boxfirst', 0)]
    all_recs = {name: [] for name, _ in arms}
    snap_feas = {}

    for n, g in enumerate(gs):
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        for seed in range(6):
            net = nets[seed]
            for arm_name, trig in arms:
                req_out, feas = run_and_audit_episode(g, slots, model, net, seed, req, trig, prior_map)
                all_recs[arm_name].extend(req_out)
                if arm_name == 'orig' and seed == 0:
                    snap_feas[(feas['scene'], feas['frame'])] = feas
        if (n + 1) % 21 == 0:
            print(f'{n+1}/105 snapshots audited (per-slot parity OK)', flush=True)

    # Save per-request misses for all 4 arms
    misses_out = {
        arm: [r for r in all_recs[arm] if r['status'] != 'complete']
        for arm, _ in arms
    }
    save(OUT / 'misses.json', misses_out)
    save(OUT / 'snap_feas.json', list(snap_feas.values()))

    lines = []
    lines.append('=== PER-SLOT PARITY ===')
    lines.append('PASS: All 105 snapshots x 6 seeds x 5 slots = 3150 slots matched dev6/rows.json exactly on (changed, sentC, sentP, effC, effP, rxC, rxP, vehicles).')

    lines.append('\n=== DEMAND-WEIGHTED vs SCENE-EQUAL-WEIGHTED (pair_v2_K5r, 6 seeds, 105 dev snaps) ===')
    sc_s5 = {}
    sc_c5 = {}
    for arm, _ in arms:
        rs = all_recs[arm]
        dw_s5 = 100.0 * sum(1 for r in rs if r['status'] == 'complete') / len(rs)
        cars = collections.defaultdict(list)
        for r in rs:
            cars[(r['scene'], r['frame'], r['seed'], r['car'])].append(r['status'] == 'complete')
        dw_c5 = 100.0 * sum(1 for vs in cars.values() if all(vs)) / len(cars)
        scenes, s5_arr, c5_arr = scene_stats(rs)
        sc_s5[arm] = s5_arr
        sc_c5[arm] = c5_arr
        cnt = collections.Counter(r['status'] for r in rs if r['status'] != 'complete')
        uniq_fail = {(r['scene'], r['frame'], r['car'], r['obj']) for r in rs if r['status'] != 'complete'}
        lines.append(
            f"{arm:8s} n={len(rs)} fail={sum(cnt.values())} (uniq={len(uniq_fail)}) "
            f"DW_s5={dw_s5:.2f}% SE_s5={s5_arr.mean():.2f}% DW_car5={dw_c5:.2f}% SE_car5={c5_arr.mean():.2f}% "
            f"breakdown={dict(cnt)}"
        )

    lines.append('\n=== STATISTICAL TESTS vs orig (21 scenes, paired) ===')
    for arm in ['slack1', 'slack2', 'boxfirst']:
        for label, d in [('s5%', sc_s5[arm] - sc_s5['orig']), ('car5%', sc_c5[arm] - sc_c5['orig'])]:
            m = float(d.mean())
            hw = float(student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
            pos = int((d > 1e-12).sum())
            neg = int((d < -1e-12).sum())
            tie = int(len(d) - pos - neg)
            p_sign = float(binomtest(pos, pos + neg, 0.5).pvalue) if (pos + neg) > 0 else 1.0
            try:
                p_wilc = float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue) if (pos + neg) > 0 else 1.0
            except Exception:
                p_wilc = float('nan')
            lines.append(
                f"{arm:8s}-orig {label:5s} mean={m:+.3f} 95%CI=[{m-hw:+.3f},{m+hw:+.3f}] "
                f"W/T/L={pos}/{tie}/{neg} sign_p={p_sign:.4f} wilcoxon_p={p_wilc:.4f}"
            )

    lines.append('\n=== FAILURE SET INTERSECTION / DIFFERENCE ===')
    sets_pool = {arm: {(r['scene'], r['frame'], r['seed'], r['car'], r['obj']) for r in misses_out[arm]} for arm, _ in arms}
    sets_uniq = {arm: {(r['scene'], r['frame'], r['car'], r['obj']) for r in misses_out[arm]} for arm, _ in arms}
    core_pool = set.intersection(*sets_pool.values())
    core_uniq = set.intersection(*sets_uniq.values())
    lines.append(f"All-4-arm intersection: pooled={len(core_pool)}, unique={len(core_uniq)}")
    for a1, a2 in [('orig', 'slack1'), ('slack1', 'slack2'), ('slack1', 'boxfirst'), ('slack2', 'boxfirst')]:
        sp1, sp2 = sets_pool[a1], sets_pool[a2]
        su1, su2 = sets_uniq[a1], sets_uniq[a2]
        lines.append(
            f"  {a1:8s} vs {a2:8s}: pooled(only1={len(sp1-sp2)}, both={len(sp1&sp2)}, only2={len(sp2-sp1)}) "
            f"| unique(only1={len(su1-su2)}, both={len(su1&su2)}, only2={len(su2-su1)})"
        )

    lines.append('\n=== SLACK1 REMAINING UNSCHEDULED & PARTIAL ATTRIBUTION ===')
    s1_unsched = [r for r in misses_out['slack1'] if r['status'] == 'unscheduled']
    s1_other = [r for r in misses_out['slack1'] if r['status'] != 'unscheduled']
    cats = collections.Counter(classify_unsched(r) for r in s1_unsched)
    lines.append(f"slack1 unscheduled total={len(s1_unsched)}, other_misses={collections.Counter(r['status'] for r in s1_other)}")
    for k in sorted(cats):
        lines.append(f"  {k}: {cats[k]}")
    # Unique breakdown
    uniq_cat = collections.defaultdict(set)
    for r in s1_unsched:
        uniq_cat[classify_unsched(r)].add((r['scene'], r['frame'], r['car'], r['obj']))
    lines.append('Unique (scene, frame, car, obj) counts per category:')
    for k in sorted(uniq_cat):
        lines.append(f"  {k}: {len(uniq_cat[k])}")

    # Additional flags on unscheduled eligible demands
    elig_un = [r for r in s1_unsched if r['eligible']]
    lines.append(f"Eligible unscheduled={len(elig_un)}:")
    lines.append(f"  never in private stream across 5 slots: {sum(1 for r in elig_un if r['in_priv_slots']==0)}")
    lines.append(f"  chosen common had >=144b room (pred) in >=1 slot: {sum(1 for r in elig_un if r['chosen_common_fits_slots']>0)}")
    lines.append(f"  ANY cand common had >=144b room (pred) in >=1 slot: {sum(1 for r in elig_un if r['any_cand_common_fits_slots']>0)}")
    lines.append(f"  joint Common-only 5-slot feasible snapshot: {sum(1 for r in elig_un if snap_feas[(r['scene'], r['frame'])]['joint_common_all_fit'])}")

    lines.append('\n=== 5-SLOT JOINT COMMON-ONLY FEASIBILITY (SUFFICIENT CHECK, ALL 105 SNAPS) ===')
    n_fit = sum(1 for v in snap_feas.values() if v['joint_common_all_fit'])
    unfit_snaps = [v for v in snap_feas.values() if not v['joint_common_all_fit']]
    lines.append(f"Feasible snapshots (all unique critical boxes fit in Common alone): {n_fit}/105")
    lines.append(f"Infeasible snapshots (under Common-only sufficient check): {len(unfit_snaps)}/105")
    for v in unfit_snaps[:15]:
        lines.append(f"  scene={v['scene']} frame={v['frame']} uniq_objs={v['n_uniq_objs']} need={v['total_uniq_box_bits']}b caps={v['common_slot_caps']} unfit_boxes={v['joint_unfit_count']}")

    # Scene concentration of slack1 unscheduled misses
    sc_cnt = collections.Counter(r['scene'] for r in s1_unsched)
    lines.append(f"\nslack1 unscheduled misses by scene (top 10): {sc_cnt.most_common(10)}")

    text = '\n'.join(lines)
    (OUT / 'report.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        run()
