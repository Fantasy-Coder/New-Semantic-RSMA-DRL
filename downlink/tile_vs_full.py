import io
import json
import math
import zipfile
import zlib
import numpy as np

FRAMES_PATH = r"E:\Graduation_project\project-main\external\v2x-sim\frames.jsonl"
BEV_PATH = r"E:\Graduation_project\project-main\external\v2x-sim\bev.zip"

FC_GHZ = 5.9
BW = 180_000.0   # 5G NR 1 RB
DT = 0.001       # 1 ms slot
ETA = 0.8
PT_DBM = 10.0 * math.log10(126.0)  # 21 dBm
NOISE_DBM = -174.0 + 10.0 * math.log10(BW) + 7.0
INDEX_BITS = 6   # minimal 0..63 tile id, no CRC/complex header
HORIZONS = [1, 2, 3, 5, 8, 10]


def pl_umi_los_db(d_2d, h_bs=10.0, h_ut=1.5):
    d_3d = math.sqrt(d_2d ** 2 + (h_bs - h_ut) ** 2)
    return 32.4 + 21.0 * math.log10(d_3d) + 20.0 * math.log10(FC_GHZ)


def pl_umi_nlos_db(d_2d, h_bs=10.0, h_ut=1.5):
    d_3d = math.sqrt(d_2d ** 2 + (h_bs - h_ut) ** 2)
    los = pl_umi_los_db(d_2d, h_bs, h_ut)
    nlos = 22.4 + 35.3 * math.log10(d_3d) + 21.3 * math.log10(FC_GHZ) - 0.3 * (h_ut - 1.5)
    return max(los, nlos)


def cap_bits_per_slot(pl_db):
    snr_db = PT_DBM - pl_db - NOISE_DBM
    snr = 10.0 ** (snr_db / 10.0)
    return int(ETA * BW * DT * math.log2(1.0 + snr))


def pack_greedy_tiles(order, tile_bits, tile_veh, total_veh, budget_bits):
    used = 0
    got_veh = 0
    got_tiles = 0
    for idx in order:
        cost = tile_bits[idx]
        if used + cost <= budget_bits:
            used += cost
            if tile_veh[idx] > 0:
                got_veh += tile_veh[idx]
                got_tiles += 1
    return got_veh / total_veh if total_veh > 0 else 1.0, got_tiles


def main():
    train_frames = []
    with open(FRAMES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] == "train" and rec["frame"] == 50:
                train_frames.append(rec)

    rng = np.random.default_rng(42)
    z = zipfile.ZipFile(BEV_PATH, "r")

    full_bits_list = []
    all_tiles_bits_list = []
    veh_tiles_bits_list = []
    n_veh_tiles_list = []

    results = {
        mode: {
            t: {"full_cov": [], "rand_cov": [], "sem_cov": [], "sem_tile_cov": [], "full_done": []}
            for t in HORIZONS
        }
        for mode in ("LOS", "NLOS")
    }

    for rec in train_frames:
        rsu_xy = np.array(rec["sensors"]["0"]["ego_t"][:2])
        car_ids = [k for k in sorted(rec["sensors"].keys()) if k != "0"]
        if not car_ids:
            continue
        max_d = max(
            max(float(np.linalg.norm(np.array(rec["sensors"][k]["ego_t"][:2]) - rsu_xy)), 1.0)
            for k in car_ids
        )

        arr = np.load(io.BytesIO(z.read(rec["offline_labels"]["0"])))["arr_0"]
        full_bits = len(zlib.compress(arr.tobytes(), level=9)) * 8
        full_bits_list.append(full_bits)

        tile_bits = []
        tile_veh = []
        for r in range(8):
            for c in range(8):
                tile = arr[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32]
                b = len(zlib.compress(tile.tobytes(), level=9)) * 8 + INDEX_BITS
                v = int((tile == 10).sum())
                tile_bits.append(b)
                tile_veh.append(v)

        total_veh = sum(tile_veh)
        n_veh_tiles = sum(1 for v in tile_veh if v > 0)
        all_tiles_bits_list.append(sum(tile_bits))
        veh_tiles_bits_list.append(sum(b for b, v in zip(tile_bits, tile_veh) if v > 0))
        n_veh_tiles_list.append(n_veh_tiles)

        sem_order = sorted(range(64), key=lambda i: (-(tile_veh[i] / tile_bits[i]), i))
        rand_order = rng.permutation(64).tolist()

        for mode, pl_fn in (("LOS", pl_umi_los_db), ("NLOS", pl_umi_nlos_db)):
            per_slot = cap_bits_per_slot(pl_fn(max_d))
            for t in HORIZONS:
                budget = per_slot * t
                full_done = 1.0 if budget >= full_bits else 0.0
                rand_cov, _ = pack_greedy_tiles(rand_order, tile_bits, tile_veh, total_veh, budget)
                sem_cov, sem_tiles = pack_greedy_tiles(sem_order, tile_bits, tile_veh, total_veh, budget)
                sem_tile_cov = sem_tiles / n_veh_tiles if n_veh_tiles > 0 else 1.0

                d = results[mode][t]
                d["full_done"].append(full_done)
                d["full_cov"].append(full_done)
                d["rand_cov"].append(rand_cov)
                d["sem_cov"].append(sem_cov)
                d["sem_tile_cov"].append(sem_tile_cov)

    z.close()

    def stats(x):
        a = np.array(x)
        return f"P10={np.percentile(a,10):.0f}, P50={np.percentile(a,50):.0f}, P90={np.percentile(a,90):.0f}"

    print("=== 80 Train Scenes (frame 50), 256x256 multi-class uint8, zlib(9) ===")
    print(f"Whole-map zlib bits           : {stats(full_bits_list)}")
    print(f"All 64 tiles (zlib+6b id) bits: {stats(all_tiles_bits_list)}")
    print(f"Overhead ratio (64 tiles/full): median={np.median(np.array(all_tiles_bits_list)/np.array(full_bits_list)):.2f}x")
    print(f"Vehicle-only tiles bits       : {stats(veh_tiles_bits_list)}  (count: {stats(n_veh_tiles_list)})")
    print(f"Vehicle tiles / Whole-map ratio: median={np.median(np.array(veh_tiles_bits_list)/np.array(full_bits_list)):.2f}x")

    for mode in ("LOS", "NLOS"):
        print(f"\n=== 1 RB x 1 ms Worst-User Broadcast ({mode}) ===")
        print(f"{'t(ms)':>5} | {'整图完成率':>10} | {'随机分块车辆覆盖':>16} | {'重点分块车辆覆盖':>16} | {'含车块覆盖率':>12}")
        print("-" * 72)
        for t in HORIZONS:
            d = results[mode][t]
            print(
                f"{t:5d} | {100*np.mean(d['full_done']):9.1f}% | "
                f"{100*np.mean(d['rand_cov']):15.1f}% | "
                f"{100*np.mean(d['sem_cov']):15.1f}% | "
                f"{100*np.mean(d['sem_tile_cov']):11.1f}%"
            )


if __name__ == "__main__":
    main()
