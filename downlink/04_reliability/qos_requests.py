"""Shared critical-request extraction and common-stream fit check."""
import numpy as np
from .dev6 import a
from .droo_fair_audit import eval_common_cand


def requests(g):
    req = []
    unique = {}
    for u, s in enumerate(g):
        for k, o in s['o'].items():
            d, v = np.asarray(o['motion'], dtype=float)
            assert np.isfinite([d, v]).all()
            distance = np.linalg.norm(d)
            tcpa = np.clip(-d.dot(v) / max(v.dot(v), 1e-9), 0, 2)
            gap = np.linalg.norm(d + tcpa * v)
            if not (3 <= distance <= 30 and gap <= 15):
                continue
            assert np.isclose(o['rel'], 1 - gap / 30)
            raw = o['bytes'][1]
            assert len(raw) * 8 == 96 and raw == unique.setdefault(k, raw)
            req.append(dict(
                car=u, obj=k, distance=distance, cpa=gap, t_cpa=tcpa,
                local_points=int(o['f'][6]),
                eligible=bool(max(o['base'][1:3]) > o['base'][0]),
            ))
    return req, len(unique)


def check_common(g, slot, req, n):
    H, G, post = slot
    h, var, S = post(g, H, .02, np.random.default_rng(a.seed(g, 0)))
    c, w = eval_common_cand(h, var, S)
    cap = int(c[2][:, 0].min()) // 8 * 8
    rates = a.ar.rates(G[None], w[None], a.RES)[0, 0, :, 0]
    assert a.ref.HEADER == 48
    bits = n * (96 + a.ref.HEADER)
    decoded = min((rates[r['car']] for r in req), default=0.)
    return dict(
        union_bits=bits, scheduled_cap=cap, min_target_actual=decoded,
        fits=bool(bits <= cap and bits <= decoded) if req else None,
    )
