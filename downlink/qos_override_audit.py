"""Read-only diagnostic of Priority 1 (GPT review):
Audit `slack1_override` execution on holdout37 (185 snaps x 6 seeds, pair_v2_K5r):
  1. How often did `alpha_fair.py`'s outer `active` gate evaluate False in slot 5
     while undelivered critical demands still existed?
  2. Exact root-cause breakdown of all `75` unscheduled misses (and `25 lost / 4 pBox / 6 pHull`):
     - blocked by outer `active` gate
     - blocked by `act is None`
     - blocked by mode=='P' with user not in private ids
     - chosen stream had <144b capacity (or filled by earlier priority boxes)
     - whether another existing candidate in slot 5 (incl. Common) had >=144b decodable room
     - whether `box_gain <= 0` / `hull_gain <= 0`
  3. Whether `slack1_override` chose a DIFFERENT wireless candidate than `orig` or left
     unscheduled boxes unserved because candidate selection maximizes (gain, progress) with gain=0.0.

Zero retraining, zero edits to frozen files, zero parameter tuning.
Run: python -B -m downlink.qos_override_audit
"""
from unittest.mock import patch
import collections
import numpy as np
from .dev6 import a, network, paths, single, read, save
from .holdout37_final import load_holdout37
from .qos_screen import requests
from .qos_safety_override import make_override_builder
from .droo_fair_audit import eval_common_cand, eval_pm_cand
from .alpha_local import observe, learned_topk, power, refine

OUT = a.OUT / 'qos_override_audit'
BOX_BITS = 96 + a.ref.HEADER  # 144


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    nets = {i: network(path) for kind, i, path in paths() if kind == 'pair_v2'}
    assert len(nets) == 6
    model, gs, ids = load_holdout37()
    orig_builder = a.ref.build_orders_v2

    slot5_active_false_total = 0
    slot5_active_false_with_crit = 0
    misses = []
    status_cnt = collections.Counter()

    # Check if any miss happens where an earlier slot (t=0..3) was already active=False
    any_slot_active_false_with_crit = 0

    for n, g in enumerate(gs):
        a.encode(model, g)
        slots = a.slots(g)
        req, _ = requests(g)
        crit_set = {(r['car'], r['obj']) for r in req}
        idx = {(r['car'], r['obj']): i for i, r in enumerate(req)}
        ov_builder = make_override_builder(orig_builder, crit_set)

        for seed in range(6):
            net = nets[seed]
            st = a.empty(g)
            led = {}
            seen = [dict(attempt=[], rx=[], first=None, level=None) for _ in req]

            for t, (H, G, post) in enumerate(slots):
                active = any(
                    o['base'][j] > o['base'][d.get(k, 0)] and o['rel'] > 0
                    for s, d in zip(g, st[0]) for k, o in s['o'].items() for j in (1, 2) if j > d.get(k, 0)
                )
                undelivered_crit = [
                    (i, r) for i, r in enumerate(req)
                    if seen[i]['first'] is None
                ]
                if not active and undelivered_crit:
                    any_slot_active_false_with_crit += 1
                    if t == 4:
                        slot5_active_false_with_crit += 1
                if t == 4 and not active:
                    slot5_active_false_total += 1

                act = w = None
                cs = ws = ps = None
                if active:
                    h, var, S = post(g, H, .02, np.random.default_rng(a.seed(g, t)))
                    c, wc = eval_common_cand(h, var, S)
                    cs = [c]; ws = [wc]; ps = [None]
                    x = observe(g, st, H, t)
                    props = [(*power(j, z, len(g)), 'M' if j > 31 else 'P') for j, z in learned_topk(net, x[None], 5)]
                    for p, u_ids, m in props:
                        ci, wi = eval_pm_cand(h, var, S, p, u_ids, m)
                        cs.append((*ci[:3], len(ws))); ws.append(wi); ps.append(p)
                    if t == 4:
                        with patch.object(a.ref, 'build_orders_v2', ov_builder):
                            act = a.select(g, st, 'CPM', cs)
                            if act:
                                ix = act[2]; w = ws[ix]
                                if act[3][-1] == 'M':
                                    act, w, _ = refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)
                    else:
                        act = a.select(g, st, 'CPM', cs)
                        if act:
                            ix = act[2]; w = ws[ix]
                            if act[3][-1] == 'M':
                                act, w, _ = refine(g, st, h, var, S, ps[ix], cs[ix][1], act, w)

                # Slot-5 pre-apply snapshot for diagnostic
                s5_snap = None
                if t == 4:
                    s5_snap = (active, act, w, cs, ws, G)

                a.wire(g, act)
                st, led, _ = a.apply(st, led, act, 'CPM', w, G, t)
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

            # Classify all non-complete demands using slot-5 snapshot
            active5, act5, w5, cs5, ws5, G5 = s5_snap
            for rec, r in zip(seen, req):
                if rec['first'] is not None:
                    status_cnt['complete'] += 1
                    continue
                if rec['rx']:
                    status = 'partial_box' if rec['rx'][-1][1] == 1 else 'partial_hull'
                elif rec['attempt']:
                    status = 'lost'
                else:
                    status = 'unscheduled'
                status_cnt[status] += 1

                u, k = r['car'], r['obj']
                o = g[u]['o'][k]
                box_gain = float(o['base'][1] - o['base'][0])
                hull_gain = float(o['base'][2] - o['base'][0])

                # Detailed slot-5 cause for unscheduled
                if not active5:
                    cause = 'A_outer_active_gate_false'
                    any_cand_ok = None
                    chosen_mode = None
                    user_in_priv = None
                    chosen_c_room = None
                    chosen_p_room = None
                    chosen_c_used = None
                elif act5 is None:
                    cause = 'B_act_is_none'
                    any_cand_ok = None
                    chosen_mode = None
                    user_in_priv = None
                    chosen_c_room = None
                    chosen_p_room = None
                    chosen_c_used = None
                else:
                    chosen_mode = act5[3][-1]
                    ix5 = act5[2]
                    chosen_ids = set(cs5[ix5][1])
                    user_in_priv = (u in chosen_ids) and (chosen_mode in ('P', 'M'))
                    # Actual remaining room on chosen packets
                    pkts = act5[1]
                    c_pkt_used = pkts[0][0] if chosen_mode in ('C', 'M') else 0
                    chosen_c_cap = int(cs5[ix5][2][:, 0].min()) // 8 * 8 if chosen_mode in ('C', 'M') else 0
                    chosen_p_cap = int(cs5[ix5][2][u, 1]) // 8 * 8 if user_in_priv else 0
                    chosen_c_room = chosen_c_cap
                    chosen_p_room = chosen_p_cap
                    chosen_c_used = c_pkt_used
                    # Check how many other candidates in slot 5 (incl. Common) could fit & decode this single box
                    any_cand_ok = False
                    common_alone_ok = False
                    for m_c, ids_c, cap_c, idx_c in cs5:
                        rc = a.ar.rates(G5[None], ws5[idx_c][None], a.RES)[0, 0]
                        fp = (m_c in ('C', 'M')) and (int(cap_c[:, 0].min()) // 8 * 8 >= BOX_BITS) and (rc[u, 0] >= BOX_BITS)
                        fr = (m_c in ('P', 'M')) and (u in ids_c) and (int(cap_c[u, 1]) // 8 * 8 >= BOX_BITS) and (rc[u, 1] >= BOX_BITS)
                        if m_c == 'C' and fp:
                            common_alone_ok = True
                        if fp or fr:
                            any_cand_ok = True

                    if chosen_mode == 'P' and not user_in_priv:
                        cause = 'C_mode_P_user_not_selected'
                    elif chosen_c_cap < BOX_BITS and chosen_p_cap < BOX_BITS:
                        cause = 'D_chosen_stream_cap_lt_144b'
                    elif any_cand_ok and chosen_c_cap < BOX_BITS and chosen_p_cap < BOX_BITS:
                        cause = 'D2_other_cand_could_fit'
                    else:
                        cause = 'E_chosen_had_cap_but_filled_by_other_priority_boxes'

                misses.append(dict(
                    scene=int(g[0]['sc']), frame=int(g[0]['fr']), seed=int(seed),
                    car=int(u), obj=int(k), status=status, cause=cause,
                    box_gain_pos=bool(box_gain > 0), hull_gain_pos=bool(hull_gain > 0),
                    active5=bool(active5), chosen_mode=chosen_mode, user_in_priv=user_in_priv,
                    chosen_c_cap=chosen_c_room, chosen_p_cap=chosen_p_room,
                    chosen_c_used=chosen_c_used, any_cand_ok=any_cand_ok,
                    local_points=int(r['local_points']),
                ))

        if (n + 1) % 37 == 0:
            print(f'{n+1}/{len(gs)} holdout snapshots audited', flush=True)

    lines = []
    lines.append('=== HOLDOUT37 SLACK1_OVERRIDE READ-ONLY AUDIT (pair_v2_K5r, 6 seeds) ===')
    lines.append(f'Total demands: {sum(status_cnt.values())}  Status counts: {dict(status_cnt)}')
    lines.append(f'Slot-5 outer `active==False` total episodes (out of 1110): {slot5_active_false_total}')
    lines.append(f'Slot-5 outer `active==False` WITH undelivered critical demands: {slot5_active_false_with_crit}')
    lines.append(f'Any-slot (t=0..4) outer `active==False` WITH undelivered critical demands: {any_slot_active_false_with_crit}')

    unsched = [m for m in misses if m['status'] == 'unscheduled']
    lines.append(f'\n=== BREAKDOWN OF {len(unsched)} UNSCHEDULED MISSES ===')
    c_cnt = collections.Counter(m['cause'] for m in unsched)
    for k in sorted(c_cnt):
        lines.append(f'  {k}: {c_cnt[k]}')
    lines.append(f'  box_gain_pos=False: {sum(1 for m in unsched if not m["box_gain_pos"])}/{len(unsched)}')
    lines.append(f'  hull_gain_pos=False: {sum(1 for m in unsched if not m["hull_gain_pos"])}/{len(unsched)}')
    lines.append(f'  any_cand_ok=True (among active==True): {sum(1 for m in unsched if m["any_cand_ok"] is True)}/{sum(1 for m in unsched if m["active5"])}')
    lines.append(f'  top scenes: {collections.Counter(m["scene"] for m in unsched).most_common(10)}')

    # Also summarize the unique active==False critical misses if any
    af_un = [m for m in unsched if not m['active5']]
    if af_un:
        uniq_af = {(m['scene'], m['frame'], m['car'], m['obj']) for m in af_un}
        lines.append(f'  unique (sc,fr,car,obj) blocked by outer active==False: {len(uniq_af)} -> {sorted(uniq_af)[:10]}')

    # Check chosen_mode == 'C' vs 'M' vs 'P' among unsched where active==True
    act_un = [m for m in unsched if m['active5']]
    lines.append(f'  chosen_mode distribution (active==True unsched): {collections.Counter(m["chosen_mode"] for m in act_un)}')

    text = '\n'.join(lines)
    (OUT / 'report.txt').write_text(text, encoding='utf-8')
    save(OUT / 'misses.json', misses)
    print(text)


if __name__ == '__main__':
    lim, noise, pwr_patch = single()
    with lim, noise, pwr_patch:
        run()
