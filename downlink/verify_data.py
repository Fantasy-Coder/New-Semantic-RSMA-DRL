"""Read-only integrity checks. No sensor rasterization, task scoring or radio use."""
from collections import Counter
import json
import zipfile
if __package__:
    from .data_access import ROOT, REV, META, checksum
    from .index_sources import SPLIT
else:
    from data_access import ROOT, REV, META, checksum
    from index_sources import SPLIT


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    report = json.loads((ROOT/"catalog.json").read_text("utf8"))
    require(report["revision"] == REV and not report["exceptions"]
            and not report["incomplete_agent_pairs"], "metadata mismatch")
    for name, (size, sha) in META.items():
        path = ROOT/name
        require(path.stat().st_size == size and checksum(path) == sha, name)
    index = json.loads((ROOT/"lidar-index.json").read_text("utf8"))
    sizes = {p.name:p.stat().st_size for p in ROOT.glob("lidar*.range")}
    require(len(sizes) == 57 and sum(sizes.values()) == 18374150158, "range coverage")
    require(len(index) == 47338, "lidar count")
    for name, (file, pos, size, method, crc, length) in index.items():
        require(file in sizes and 0 <= pos < pos+size <= sizes[file], name)
        require(method in (0,8) and 0 <= crc <= 0xffffffff and length > 0
                and length % 20 == 0, "raw sensor format: " + name)
    with zipfile.ZipFile(ROOT/"bev.zip") as z:
        bev = {name for name in z.namelist() if not name.endswith('/')}
        require(len(bev) == 47338 and z.testzip() is None, "BEV archive")
    splits = {}
    for split in ("train","val","test"):
        for name in (SPLIT/(split+"_scenes.txt")).read_text().split():
            require(int(name) not in splits, "duplicate scene")
            splits[int(name)] = split
    used, labels, tokens = set(), set(), set()
    scenes, counts = Counter(), Counter()
    with (ROOT/"frames.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            scene = row["scene_index"]
            require(splits[scene] == row["split"] and scenes[scene] == row["frame"],
                    "split or sequence error")
            require(row["sample_token"] not in tokens, "repeated sample")
            tokens.add(row["sample_token"])
            scenes[scene] += 1
            counts[row["split"]] += 1
            agents = row["sensors"]
            require("0" in agents and 3 <= len(agents) <= 6 and
                    set(agents) == set(row["offline_labels"]), "agent mismatch")
            for k, entry in agents.items():
                a, b = entry["file"], row["offline_labels"][k]
                require(a in index and b in bev and a not in used and b not in labels,
                        "unaligned source: " + a)
                require(a.replace("/LIDAR_TOP_", "/BEV_TOP_").replace(".pcd.bin",".npz") == b,
                        "label stem: " + a)
                require(all(len(entry[t]) == n for t,n in
                            [("sensor_t",3),("ego_t",3),("sensor_q",4),("ego_q",4)]),
                        "pose fields: " + a)
                used.add(a)
                labels.add(b)
    require(len(scenes) == 100 and set(scenes.values()) == {100}, "scene lengths")
    require(counts == {"train":8000, "val":1000, "test":1000}, "official split")
    require(len(used) == len(labels) == 47300, "observation count")
    print(json.dumps(dict(revision=REV, scenes=len(scenes), frames=counts,
                          paired_observations=len(used), rsu_observations=len(tokens),
                          vehicle_observations=len(used)-len(tokens),
                          unused_lidar_members=len(index)-len(used),
                          unused_bev_members=len(bev)-len(labels),
                          ordinary_lidar_ranges=len(sizes), range_bytes=sum(sizes.values()),
                          input_archive_bytes=sum(sizes.values())+sum(v[0] for v in META.values()),
                          catalogue_sha256=checksum(ROOT/"frames.jsonl"),
                          index_sha256=checksum(ROOT/"lidar-index.json")),
                     indent=2))


if __name__ == "__main__":
    main()
