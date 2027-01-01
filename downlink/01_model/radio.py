"""D1: downlink-only mathematical primitives. No rollout, fitting or simulation entry point.

Channels use rows h^H, precoders use columns. API indices are vehicle ids 1..5.
The scheduler sees predicted rows only. Actual rows occur only in receive().
"""
from dataclasses import dataclass
from math import floor, log2, pi, sqrt
from typing import Mapping
import numpy as np

from .packets import bits, capacity_to_blocks, MAX_USERS


@dataclass(frozen=True)
class Radio:
    antennas: int = 4
    hz: float = 1_260_000.0
    watts: float = 0.126
    dt: float = 0.005
    carrier: float = 5.9e9
    noise_figure_db: float = 7.0
    usable: float = 0.8
    delay: float = 0.0001
    rician: float = 1.0

    def __post_init__(self):
        if not (self.antennas > 0 and self.hz > 0 and self.watts > 0 and self.carrier > 0
                and 0 <= self.delay < self.dt and 0 < self.usable <= 1 and self.rician >= 0):
            raise ValueError("invalid radio configuration")

    @property
    def noise(self):
        return self.hz * 10 ** ((-174 + self.noise_figure_db - 30)/10)

    def capacity(self, gamma: float) -> int:
        return floor(self.usable * self.hz * self.dt * log2(1 + gamma))


def evolve(z, innovation, speed_mps, seconds, radio: Radio):
    """One transition. Supply independent circular complex normal innovations."""
    from scipy.special import j0
    if seconds < 0 or speed_mps < 0:
        raise ValueError("invalid time or speed")
    b = j0(2*pi*radio.carrier*speed_mps*seconds/299792458.0)
    return b*np.asarray(z) + sqrt(max(0., 1.-b*b))*np.asarray(innovation)


def channel_row(relative_xyz, z, radial_mps, frame_offset_s, radio: Radio):
    delta = np.asarray(relative_xyz, dtype=float)
    z = np.asarray(z, dtype=complex)
    d = float(np.linalg.norm(delta))
    if delta.shape != (3,) or not d > 0 or z.shape != (radio.antennas,) or frame_offset_s < 0:
        raise ValueError("invalid geometry or fading")
    wavelength = 299792458.0 / radio.carrier
    k = radio.rician
    amplitude = wavelength/(4*pi*d)
    phase = pi*np.arange(radio.antennas)*delta[0]/d - 2*pi*(d+radial_mps*frame_offset_s)/wavelength
    h = amplitude*(sqrt(k)*np.exp(1j*phase)+z)/sqrt(1.+k)
    return h.conj()


def _unit(v):
    norm = np.linalg.norm(v)
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("degenerate beam")
    return v / norm


@dataclass(frozen=True)
class Transmission:
    # id 0 denotes the common codeword, positive ids denote private codewords.
    receivers: tuple[int, ...]
    beams: dict[int,np.ndarray]       # effective w * sqrt(P)
    capacity: dict[int,int]           # predicted available bits

    def limits(self):
        return {i:capacity_to_blocks(c) for i,c in self.capacity.items()}


def _rates(radio, rows, receivers, beams):
    private = [i for i in beams if i != 0]
    powers = {k:{i:float(abs(rows[k] @ w)**2) for i,w in beams.items()} for k in receivers}
    out = {}
    if 0 in beams:
        out[0] = radio.capacity(min(powers[k][0]/(radio.noise+sum(powers[k][i] for i in private))
                                    for k in receivers))
    for k in private:
        if k not in powers:
            continue
        out[k] = radio.capacity(powers[k][k]/(radio.noise+sum(powers[k][i] for i in private if i!=k)))
    return out


def plan(radio: Radio, estimates: Mapping[int,np.ndarray], receivers: tuple[int,...],
         private_weights: Mapping[int,float], common_fraction: float) -> Transmission:
    """Build beams using estimated CSIT only. Empty group means silence."""
    receivers = tuple(sorted(receivers))
    users = tuple(sorted(private_weights))
    alpha = common_fraction
    if not 0. <= alpha <= 1. or len(set(receivers))!=len(receivers):
        raise ValueError("invalid split or group")
    if not receivers and not users and alpha == 0:
        return Transmission((),{}, {})
    if not receivers or not set(users).issubset(receivers) or len(users)>radio.antennas:
        raise ValueError("inconsistent group")
    if (not users) != (alpha==1) or (alpha==0 and users!=receivers):
        raise ValueError("empty stream must be removed and power returned")
    if any(not 1<=k<=MAX_USERS or np.shape(estimates[k])!=(radio.antennas,) for k in receivers):
        raise ValueError("invalid downlink receiver")
    beams = {}
    if users:
        weights = np.array([private_weights[k] for k in users],dtype=float)
        if not (np.isfinite(weights).all() and (weights>0).all()):
            raise ValueError("invalid private powers")
        H = np.stack([estimates[k] for k in users])
        p = radio.watts*(1-alpha)
        regularizer = len(users)*radio.noise/p
        B = H.conj().T @ np.linalg.solve(H @ H.conj().T + regularizer*np.eye(len(users)), np.eye(len(users)))
        for j,k in enumerate(users):
            beams[k] = _unit(B[:,j])*sqrt(p*weights[j]/weights.sum())
    if alpha>0:
        cols = [_unit(np.asarray(estimates[k]).conj()) for k in receivers]
        directions = list(cols)
        if np.linalg.norm(sum(cols)) > 1e-12:
            directions.append(_unit(sum(cols)))
        A = np.stack(cols,axis=1)
        directions.append(np.linalg.eigh(A@A.conj().T)[1][:,-1])
        def worst(w):
            return min(abs(estimates[k]@w)**2 /
                       (radio.noise+sum(abs(estimates[k]@v)**2 for v in beams.values()))
                       for k in receivers)
        beams[0] = _unit(max(directions,key=worst))*sqrt(radio.watts*alpha)
    return Transmission(receivers,beams,_rates(radio,estimates,receivers,beams))


def receive(radio: Radio, actual: Mapping[int,np.ndarray], tx: Transmission,
            blocks: Mapping[int,tuple[int,...]]):
    """One ideal outage test for fixed payloads. Return received ids and local ACKs.

    No empty streams, packing beyond prediction, or duplicate common/private blocks.
    The sender must re-plan with estimates before calling this if a stream is empty.
    """
    if set(blocks)!=set(tx.beams) or set(tx.capacity)!=set(tx.beams):
        raise ValueError("payload/stream mismatch")
    if sum(float(np.vdot(v,v).real) for v in tx.beams.values())>radio.watts*(1+1e-9):
        raise ValueError("power limit")
    for i,row in blocks.items():
        if (not row or len(set(row))!=len(row) or any(not 0<=b<64 for b in row)
                or bits(len(row))>tx.capacity[i]):
            raise ValueError("invalid or infeasible payload")
        if i and set(row).intersection(blocks.get(0,())):
            raise ValueError("common/private duplicate")
    result,ack={},{}
    for k in tx.receivers:
        # Per-receiver common decoding: another receiver's failure does not erase this one.
        local = _rates(radio,actual,(k,),tx.beams)
        okc = 0 not in blocks or bits(len(blocks[0]))<=local[0]
        okp = okc and k in blocks and bits(len(blocks[k]))<=local[k]
        got = set(blocks.get(0,())) if okc else set()
        if okp: got.update(blocks[k])
        result[k]=frozenset(got)
        ack[k]=(0 in blocks and okc,okp)
    return result,ack
