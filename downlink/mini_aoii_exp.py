"""Minimal closed-loop AoII experiment on real V2X-Sim 2D BEV tiles (zero training).

Compares on 20 real training scenes (frame 50), 1 RB = 180 kHz, 1 ms slot, T = 10 ms:
  1. Whole-map zlib broadcast
  2. Pure SDMA greedy (alpha = 0)
  3. Pure Common/Multicast greedy (alpha = 1)
  4. RSMA greedy (alpha in {0.0, 0.25, 0.5, 0.75, 1.0})

Reports:
  - Mean AoII (lower is better, Dizdar & Wang style)
  - Max-Car AoII (worst-case fairness)
  - Final blind-zone vehicle coverage (%)
  - S-SR (semantic value / s / Hz)
  - Real CPU decision latency (ms/slot, P50 / P95)
  - RSMA mode distribution (pure common / pure private / strict mixed)
"""
import io
import json
import math
import time
import zipfile
import zlib
import numpy as np

FRAMES_PATH = r"E:\Graduation_project\project-main\external\v2x-sim\frames.jsonl"
BEV_PATH = r"E:\Graduation_project\project-main\external\v2x-sim\bev.zip"

M = 4
BW = 180_000.0
DT = 0.001
T_SLOTS = 10
ETA = 0.8
PT = 0.126  # 21 dBm
NOISE = BW * 10.0 ** ((-174.0 + 7.0 - 30.0) / 10.0)
FC_GHZ = 5.9
SPEED_OF_LIGHT = 299792458.0
INDEX_BITS = 6
HEADER_BITS = 16  # minimal frame/slot/mask header
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def pl_umi_los_db(d_2d, h_bs=10.0, h_ut=1.5):
    d_3d = math.sqrt(d_2d ** 2 + (h_bs - h_ut) ** 2)
    return 32.4 + 21.0 * math.log10(d_3d) + 20.0 * math.log10(FC_GHZ)


def pl_umi_nlos_db(d_2d, h_bs=10.0, h_ut=1.5):
    d_3d = math.sqrt(d_2d ** 2 + (h_bs - h_ut) ** 2)
    los = pl_umi_los_db(d_2d, h_bs, h_ut)
    nlos = 22.4 + 35.3 * math.log10(d_3d) + 21.3 * math.log10(FC_GHZ) - 0.3 * (h_ut - 1.5)
    return max(los, nlos)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def build_rzf(H, p_priv):
    k = H.shape[0]
    reg = k * NOISE / max(p_priv, 1e-15)
    B = H.conj().T @ np.linalg.solve(H @ H.conj().T + reg * np.eye(k), np.eye(k))
    return [unit(B[:, j]) for j in range(k)]


def best_common_beam(H, eff_p):
    k = H.shape[0]
    cols = [unit(H[i].conj()) for i in range(k)]
    cands = list(cols)
    if np.linalg.norm(sum(cols)) > 1e-12:
        cands.append(unit(sum(cols)))
    A = np.stack(cols, axis=1)
    cands.append(np.linalg.eigh(A @ A.conj().T)[1][:, -1])

    def worst(w):
        return min(
            abs(H[i] @ w) ** 2 / (NOISE + sum(abs(H[i] @ v) ** 2 for v in eff_p))
            for i in range(k)
        )

    return max(cands, key=worst)


def compute_beams_and_caps(H, alpha, backoff=1.0):
    k = H.shape[0]
    if alpha == 0.0:
        wp = build_rzf(H, PT)
        eff_p = [wp[i] * math.sqrt(PT / k) for i in range(k)]
        cap_p = []
        for i in range(k):
            sig = abs(H[i] @ eff_p[i]) ** 2
            intf = sum(abs(H[i] @ eff_p[j]) ** 2 for j in range(k) if j != i)
            cap_p.append(int(backoff * ETA * BW * DT * math.log2(1.0 + sig / (NOISE + intf))))
        return None, eff_p, 0, cap_p
    if alpha == 1.0:
        wc = best_common_beam(H, []) * math.sqrt(PT)
        cap_c = min(int(backoff * ETA * BW * DT * math.log2(1.0 + abs(H[i] @ wc) ** 2 / NOISE)) for i in range(k))
        return wc, [], cap_c, [0] * k
    p_c = PT * alpha
    p_p = PT * (1.0 - alpha)
    wp = build_rzf(H, p_p)
    eff_p = [wp[i] * math.sqrt(p_p / k) for i in range(k)]
    wc = best_common_beam(H, eff_p) * math.sqrt(p_c)
    cap_c = min(
        int(backoff * ETA * BW * DT * math.log2(1.0 + abs(H[i] @ wc) ** 2 / (NOISE + sum(abs(H[i] @ v) ** 2 for v in eff_p))))
        for i in range(k)
    )
    cap_p = []
    for i in range(k):
        sig = abs(H[i] @ eff_p[i]) ** 2
        intf = sum(abs(H[i] @ eff_p[j]) ** 2 for j in range(k) if j != i)
        cap_p.append(int(backoff * ETA * BW * DT * math.log2(1.0 + sig / (NOISE + intf))))
    return wc, eff_p, cap_c, cap_p


def pack_blocks(order, tile_bits, cap_bits, exclude=()):
    excl = set(exclude)
    if cap_bits <= HEADER_BITS:
        return []
    used = HEADER_BITS
    chosen = []
    for b in order:
        if b in excl:
            continue
        cost = tile_bits[b]
        if used + cost <= cap_bits:
            used += cost
            chosen.append(b)
    return chosen


def actual_bits(blocks, tile_bits):
    return (HEADER_BITS + sum(tile_bits[b] for b in blocks)) if blocks else 0


def make_demand_weights(arr, car_xys, rsu_xy):
    """Per-car demand weight on each of the 64 tiles (distance-decayed vehicle presence)."""
    k = len(car_xys)
    veh_count = np.zeros(64, dtype=float)
    tile_centers = np.zeros((64, 2), dtype=float)
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            tile = arr[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32]
            veh_count[idx] = float((tile == 10).sum())
            # Approximate 64m x 64m BEV grid centered on RSU
            tile_centers[idx] = rsu_xy + np.array([(c - 3.5) * 8.0, (3.5 - r) * 8.0])
    total_veh = veh_count.sum()
    if total_veh <= 0:
        return np.zeros((k, 64), dtype=float)
    # Each car strongly cares about nearby vehicles (distinct per-car interest/blind region)
    weights = np.zeros((k, 64), dtype=float)
    for i, cxy in enumerate(car_xys):
        dists = np.linalg.norm(tile_centers - cxy[None, :], axis=1)
        prox = np.exp(-dists / 25.0)
        weights[i] = (veh_count / total_veh) * prox
    # Normalize each car's total demand weight to 1.0 for fair comparison
    for i in range(k):
        s = weights[i].sum()
        if s > 0:
            weights[i] /= s
    return weights


def run_episode(policy, H_est_seq, H_true_seq, tile_bits, full_bits, weights, backoff):
    k = weights.shape[0]
    got = np.zeros((k, 64), dtype=bool)
    aoii = np.zeros((k, 64), dtype=float)
    aoii_trace = []
    max_aoii_trace = []
    sem_delivered = 0.0
    latencies_ms = []
    mode_counts = {"common": 0, "private": 0, "mixed": 0, "idle": 0}
    full_sent = 0

    for t in range(T_SLOTS):
        # Update AoII for unreceived important tiles (Dizdar & Wang style)
        aoii += np.where(~got, weights, 0.0)
        H_est = H_est_seq[t]
        H_true = H_true_seq[t]
        t0 = time.perf_counter()

        if policy == "full":
            wc, _, cap_c, _ = compute_beams_and_caps(H_est, 1.0, backoff=backoff)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            true_c = min(int(ETA * BW * DT * math.log2(1.0 + abs(H_true[i] @ wc) ** 2 / NOISE)) for i in range(k))
            if cap_c <= true_c and full_sent < full_bits:
                full_sent += cap_c
                mode_counts["common"] += 1
            else:
                mode_counts["idle"] += 1
            if full_sent >= full_bits:
                sem_delivered += weights[~got].sum()
                got[:, :] = True
                aoii[:, :] = 0.0
        else:
            cand_alphas = (0.0,) if policy == "sdma" else ((1.0,) if policy == "common" else ALPHAS)
            best = None
            for alpha in cand_alphas:
                wc, eff_p, cap_c, cap_p = compute_beams_and_caps(H_est, alpha, backoff=backoff)
                c_blocks = []
                if alpha > 0.0:
                    c_scores = np.where(~got, aoii + weights, 0.0).sum(axis=0) / np.maximum(tile_bits, 1)
                    c_order = [b for b in np.argsort(-c_scores) if c_scores[b] > 0]
                    c_blocks = pack_blocks(c_order, tile_bits, cap_c)
                p_blocks = [[] for _ in range(k)]
                if alpha < 1.0:
                    for i in range(k):
                        p_scores = np.where(~got[i], aoii[i] + weights[i], 0.0) / np.maximum(tile_bits, 1)
                        p_order = [b for b in np.argsort(-p_scores) if p_scores[b] > 0]
                        p_blocks[i] = pack_blocks(p_order, tile_bits, cap_p[i], exclude=c_blocks)
                # Expected immediate AoII reduction (planning uses H_est only)
                est_gain = 0.0
                for b in c_blocks:
                    est_gain += float((aoii[:, b] + weights[:, b])[~got[:, b]].sum())
                for i in range(k):
                    for b in p_blocks[i]:
                        est_gain += float(aoii[i, b] + weights[i, b])
                if best is None or est_gain > best[0]:
                    best = (est_gain, alpha, wc, eff_p, c_blocks, p_blocks)

            _, alpha, wc, eff_p, c_blocks, p_blocks = best
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            has_c = len(c_blocks) > 0
            has_p = any(len(pb) > 0 for pb in p_blocks)
            if has_c and has_p:
                mode_counts["mixed"] += 1
            elif has_c:
                mode_counts["common"] += 1
            elif has_p:
                mode_counts["private"] += 1
            else:
                mode_counts["idle"] += 1

            need_c = actual_bits(c_blocks, tile_bits)
            for i in range(k):
                intf_p = sum(abs(H_true[i] @ v) ** 2 for v in eff_p)
                ok_c = True
                if has_c:
                    true_c = int(ETA * BW * DT * math.log2(1.0 + abs(H_true[i] @ wc) ** 2 / (NOISE + intf_p)))
                    ok_c = need_c <= true_c
                    if ok_c:
                        for b in c_blocks:
                            if not got[i, b]:
                                got[i, b] = True
                                sem_delivered += weights[i, b]
                                aoii[i, b] = 0.0
                if ok_c and p_blocks[i]:
                    need_p = actual_bits(p_blocks[i], tile_bits)
                    sig_p = abs(H_true[i] @ eff_p[i]) ** 2
                    intf_other = sum(abs(H_true[i] @ eff_p[j]) ** 2 for j in range(k) if j != i)
                    true_p = int(ETA * BW * DT * math.log2(1.0 + sig_p / (NOISE + intf_other)))
                    if need_p <= true_p:
                        for b in p_blocks[i]:
                            if not got[i, b]:
                                got[i, b] = True
                                sem_delivered += weights[i, b]
                                aoii[i, b] = 0.0

        car_aoii = aoii.sum(axis=1)
        aoii_trace.append(float(car_aoii.mean()))
        max_aoii_trace.append(float(car_aoii.max()))

    final_cov = float((weights * got).sum(axis=1).mean())
    s_sr = sem_delivered / (T_SLOTS * DT * BW) * 1e6  # scaled per MHz·s
    return (
        float(np.mean(aoii_trace)),
        float(np.mean(max_aoii_trace)),
        final_cov,
        s_sr,
        latencies_ms,
        mode_counts,
    )


def main():
    frames = []
    with open(FRAMES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] == "train" and rec["frame"] == 50:
                frames.append(rec)
    frames = frames[:20]  # quick 20-scene test

    z = zipfile.ZipFile(BEV_PATH, "r")
    prepared = []
    for rec in frames:
        rsu_xy = np.array(rec["sensors"]["0"]["ego_t"][:2])
        car_ids = [c for c in sorted(rec["sensors"].keys()) if c != "0"][:M]
        if len(car_ids) < 2:
            continue
        car_xys = [np.array(rec["sensors"][c]["ego_t"][:2]) for c in car_ids]
        arr = np.load(io.BytesIO(z.read(rec["offline_labels"]["0"])))["arr_0"]
        full_bits = len(zlib.compress(arr.tobytes(), level=9)) * 8
        tile_bits = np.array([
            len(zlib.compress(arr[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32].tobytes(), level=9)) * 8 + INDEX_BITS
            for r in range(8) for c in range(8)
        ], dtype=int)
        weights = make_demand_weights(arr, car_xys, rsu_xy)
        prepared.append((rsu_xy, car_xys, tile_bits, full_bits, weights))
    z.close()

    for label, err_var, backoff in [
        ("UMi-NLOS, Perfect CSIT (err=0.0, backoff=1.00)", 0.0, 1.00),
        ("UMi-NLOS, Imperfect CSIT (err=0.1, backoff=0.80)", 0.1, 0.80),
    ]:
        rng = np.random.default_rng(123)
        print(f"\n=== {label} | {len(prepared)} real scenes | 1 RB x 1 ms x 10 slots ===")
        print(f"{'Policy':<10} | {'Mean AoII':>9} | {'Max AoII':>8} | {'Cov(%)':>7} | {'S-SR':>7} | {'Lat P50/P95(ms)':>16} | Modes(C/P/M/I)")
        print("-" * 92)
        for policy in ("full", "sdma", "common", "rsma"):
            rng = np.random.default_rng(123)
            m_aoii, mx_aoii, covs, ssrs, lats = [], [], [], [], []
            mc = {"common": 0, "private": 0, "mixed": 0, "idle": 0}
            for rsu_xy, car_xys, tile_bits, full_bits, weights in prepared:
                k = len(car_xys)
                gains = []
                for cxy in car_xys:
                    d = max(float(np.linalg.norm(cxy - rsu_xy)), 1.0)
                    gains.append(10.0 ** (-pl_umi_nlos_db(d) / 20.0))
                z_state = (rng.normal(size=(k, M)) + 1j * rng.normal(size=(k, M))) / math.sqrt(2.0)
                H_true_seq, H_est_seq = [], []
                for _ in range(T_SLOTS):
                    innov = (rng.normal(size=(k, M)) + 1j * rng.normal(size=(k, M))) / math.sqrt(2.0)
                    z_state = 0.98 * z_state + math.sqrt(1.0 - 0.98 ** 2) * innov
                    H_true = np.array([gains[i] * z_state[i].conj() for i in range(k)])
                    if err_var > 0:
                        e = (rng.normal(size=(k, M)) + 1j * rng.normal(size=(k, M))) / math.sqrt(2.0)
                        H_est = math.sqrt(1.0 - err_var) * H_true + math.sqrt(err_var) * np.array(gains)[:, None] * e
                    else:
                        H_est = H_true
                    H_true_seq.append(H_true)
                    H_est_seq.append(H_est)
                ma, mxa, cv, sr, lt, md = run_episode(policy, H_est_seq, H_true_seq, tile_bits, full_bits, weights, backoff)
                m_aoii.append(ma); mx_aoii.append(mxa); covs.append(cv); ssrs.append(sr); lats.extend(lt)
                for key in mc:
                    mc[key] += md[key]
            tot_m = sum(mc.values())
            ms = f"{100*mc['common']/tot_m:.0f}/{100*mc['private']/tot_m:.0f}/{100*mc['mixed']/tot_m:.0f}/{100*mc['idle']/tot_m:.0f}%"
            print(
                f"{policy:<10} | {np.mean(m_aoii):9.4f} | {np.mean(mx_aoii):8.4f} | "
                f"{100*np.mean(covs):6.1f}% | {np.mean(ssrs):7.2f} | "
                f"{np.percentile(lats,50):7.3f}/{np.percentile(lats,95):7.3f} | {ms}"
            )


if __name__ == "__main__":
    main()
