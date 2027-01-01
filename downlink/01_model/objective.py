"""Offline label-bearing loss functions. Never call from the actor or action mask."""
import numpy as np
from .packets import BLOCKS
from .geometry import SIDE, centers, _transform


def vehicle_target(raw_bev, car_sensor):
    """Offline only. Use raw CARLA id 10 before any SDK class remapping."""
    raw = np.asarray(raw_bev)
    if raw.shape != (2*SIDE, 2*SIDE) or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("unexpected raw BEV label layout")
    pixels = np.rot90(raw, 1).reshape(SIDE, 2, SIDE, 2)
    annotated = (pixels != 0).any(axis=(1, 3))
    target = (pixels == 10).any(axis=(1, 3))
    # Footprint in ego coordinates, including the installation offset of the sensor.
    x, y = centers()
    rel = _transform(car_sensor["sensor_t"], car_sensor["sensor_q"])
    ex = rel[0, 0]*x + rel[0, 1]*y + rel[0, 3]
    ey = rel[1, 0]*x + rel[1, 1]*y + rel[1, 3]
    footprint = (np.abs(ex) < 2.) & (np.abs(ey) < 1.)
    return target, annotated & ~footprint


def block_ledger(local, fused_if_delivered, target, valid, owner):
    """Return local loss and 64 signed marginal gains for a single receiving car.

    owner[u] is its unique nearest RSU tile or -1. The full fusion field must
    have been computed with the SAME frozen, quantized pixelwise decoder.
    """
    local,remote,y=[np.asarray(x,dtype=np.float64) for x in (local,fused_if_delivered,target)]
    valid=np.asarray(valid,dtype=bool)
    owner=np.asarray(owner)
    if not valid.any() or not all(x.shape==valid.shape for x in (local,remote,y,owner)):
        raise ValueError("no valid task or mismatched arrays")
    if not np.issubdtype(owner.dtype,np.integer) or np.any((owner< -1)|(owner>=BLOCKS)):
        raise ValueError("invalid tile id")
    for x in (local,remote,y):
        if not np.all((x[valid]>=0)&(x[valid]<=1)):
            raise ValueError("values outside probability domain")
    base=(local-y)**2
    benefit=base-(remote-y)**2
    roi=valid & (owner>=0)
    gains=np.bincount(owner[roi],weights=benefit[roi],minlength=BLOCKS)/valid.sum()
    return float(base[valid].mean()),gains


def after_delivery(base,gains,received):
    unique=set(received)
    if any(not 0<=b<BLOCKS for b in unique):raise ValueError("bad tile id")
    return base-sum(float(gains[b]) for b in unique)


def frame_objective(local_errors,errors_at_slot_end):
    """Ex post integration. Returns frame loss and per-step training rewards."""
    local=np.asarray(local_errors,dtype=float)
    D=np.asarray(errors_at_slot_end,dtype=float)
    if local.ndim!=1 or not local.size or D.shape!=(40,local.size):
        raise ValueError("must include all receivers and all 40 steps")
    if not np.isfinite(local).all() or not np.isfinite(D).all():
        raise ValueError("unobserved receiver cannot silently drop out")
    return float(D.mean()),(local.mean()-D.mean(axis=1))/len(D)
