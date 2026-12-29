"""D1 conditional scheduling model. Consumes estimates only, never label-derived values."""
from dataclasses import dataclass
from collections.abc import Mapping
from itertools import combinations
from math import isfinite
from .radio import Radio, Transmission, plan
from .packets import BLOCKS, ENTRY_BYTES, MAX_USERS

FRACTIONS = (0.,.1,.25,.5,.75,.9,1.)
WEIGHTS = (1,2,4)
FILL = (0.,.5,1.)


@dataclass(frozen=True)
class Mode:
    group: tuple[int,...]
    private: tuple[int,...]
    alpha: float


def modes(users, antennas=4, access="rsma"):
    """Hard feasible group/power masks. No calls to the physical environment."""
    if access not in {"rsma","sdma","switch","tdma","broadcast"}:
        raise ValueError(access)
    users=tuple(sorted(users))
    if len(users)!=len(set(users)) or any(k<1 or k>MAX_USERS for k in users):
        raise ValueError("invalid user ids")
    yield Mode((),(),0.)
    for n in range(1,len(users)+1):
        for group in combinations(users,n):
            if access in {"rsma","switch","broadcast"}:
                yield Mode(group,(),1.)
            if n<=antennas and access!="broadcast" and (access!="tdma" or n==1):
                yield Mode(group,group,0.)
            if n>1 and access=="rsma":
                for m in range(1,min(n,antennas)+1):
                    for private in combinations(group,m):
                        for alpha in FRACTIONS[1:-1]:
                            yield Mode(group,private,alpha)


def ranked(users,values,cache,success,exclude=()):
    """Non-oracle rate-aware marginal utility, with repeated beneficiaries counted once each."""
    exclude=set(exclude)
    scores={}
    for k in users:
        q=success[k]
        if not isfinite(q) or not 0<=q<=1:
            raise ValueError("invalid predicted success")
        for b,v in values[k].items():
            if not 0<=b<BLOCKS or not isfinite(v):
                raise ValueError("invalid estimate")
            # A common tile can hurt one of its receivers. Sum signed gains
            # before filtering, because all successful receivers fuse the tile.
            if b in cache[k] or b in exclude or q==0: continue
            scores[b]=scores.get(b,0.)+v*q/(8*ENTRY_BYTES)
    return tuple(sorted((b for b in scores if scores[b]>0),key=lambda b:(-scores[b],b)))


def _count(limit,ratio):
    if ratio not in FILL: raise ValueError("invalid occupancy ratio")
    return (limit+1)//2 if ratio==.5 else int(limit*ratio)


@dataclass(frozen=True)
class PacketPlan:
    tx: Transmission
    blocks: dict[int,tuple[int,...]]
    removed: tuple[int,...]


def allocate(radio: Radio, estimates, mode: Mode, weights: Mapping[int,int],
             fill: Mapping[int,float], values, cache, success_estimator=None):
    """Power and rate are recomputed after pruning empty streams, before reception.

    success_estimator(tx, estimates) returns two maps, common and private,
    with the latter already accounting for the local SIC event. Default uses
    outage planning at the predicted channel. No future information argument.
    """
    private=dict(weights)
    if set(mode.private)!=set(weights) or any(w not in WEIGHTS for w in weights.values()):
        raise ValueError("inconsistent power action")
    alpha=mode.alpha
    if alpha not in FRACTIONS: raise ValueError("invalid common power")
    if set(fill)!=(set(weights)|({0} if alpha>0 else set())): raise ValueError("missing fill fraction")
    removed=[]
    for _ in range(len(weights)+2):
        selected=mode.group if alpha>0 else tuple(sorted(private))
        tx=plan(radio,estimates,selected,private,alpha)
        if not tx.beams: return PacketPlan(tx,{},tuple(removed))
        limits=tx.limits()
        if success_estimator is None:
            qc=qp={k:1. for k in selected}
        else:
            qc,qp=success_estimator(tx,estimates)
        blocks={}
        if alpha>0:
            common=ranked(selected,values,cache,qc)
            blocks[0]=common[:_count(limits[0],fill[0])]
        for k in private:
            seq=ranked((k,),values,cache,qp,blocks.get(0,()))
            blocks[k]=seq[:_count(limits[k],fill[k])]
        empty=[i for i,b in blocks.items() if not b]
        if not empty:
            return PacketPlan(tx,blocks,tuple(removed))
        removed.extend(empty)
        if 0 in empty: alpha=0.
        for k in empty:
            private.pop(k,None)
        if not private and alpha>0: alpha=1.
    raise RuntimeError("non-decreasing stream set")
