"""Build the data catalogue only. Never run perception, policy or link simulation."""
from pathlib import Path
from collections import Counter
import io
import json
import re
import zipfile
if __package__:
    from .data_access import ROOT, REV, segments
else:
    from data_access import ROOT, REV, segments

SPLIT=ROOT.parent/"coperception"/"coperception"/"utils"/"v2x_sim_scene_split"
def records(archive,key):
    # The pinned release stores these two tables as flat, pretty-printed arrays.
    # Refuse records with unexpected syntax rather than silently dropping them.
    with archive.open("v2.0/"+key+".json") as stream:
        line=stream.readline().strip()
        if line!=b"[": raise ValueError(key)
        buf=[]
        for line in stream:
            value=line.strip().rstrip(b",")
            if not value: continue
            if not buf and value==b"]": return
            if not buf and value!=b"{": raise ValueError((key,value[:50]))
            buf.append(line)
            if value==b"}":
                yield json.loads(b"".join(buf).strip().rstrip(b","))
                buf=[]
        if buf: raise ValueError(key)

def main():
    folds={}
    for split in ("train","val","test"):
        for n in (SPLIT/f"{split}_scenes.txt").read_text().split():
            if int(n) in folds:raise ValueError("split overlap")
            folds[int(n)]=split
    lidar={z.filename for _,_,_,rows in segments() for z,pos in rows}
    with zipfile.ZipFile(ROOT/"bev.zip") as z:
        bev={s for s in z.namelist() if not s.endswith("/")}
    with zipfile.ZipFile(ROOT/"v2.0.zip") as z:
        get=lambda k:json.loads(z.read("v2.0/"+k+".json"))
        scenes=get("scene")
        if set(folds)!=set(range(len(scenes))):raise ValueError("split coverage")
        frames={e["token"]:e for e in get("sample")}
        calib={e["token"]:e for e in get("calibrated_sensor")}
        sensors={e["token"]:e["channel"] for e in get("sensor")}
        rows={}
        errors=Counter()
        for rec in records(z,"sample_data"):
            file=rec["filename"]
            m=re.fullmatch(r"sweeps/(LIDAR|BEV)_TOP_id_(\d+)/(.+)",file)
            if not m:continue
            if rec['sample_token'] not in frames:errors['unknown_sample']+=1;continue
            if not rec["is_key_frame"]:errors['not_key']+=1;continue
            key=(rec["sample_token"],int(m[2]),m[1])
            if key in rows: raise ValueError(("duplicate",key))
            if rec["timestamp"]!=frames[key[0]]["timestamp"]:errors['timestamp']+=1;continue
            if file not in (lidar if m[1]=="LIDAR" else bev):errors['missing_'+m[1]]+=1;continue
            c=calib[rec["calibrated_sensor_token"]]
            if sensors[c["sensor_token"]]!=file.split("/")[1]:errors['channel']+=1;continue
            rows[key]=rec
        need={r["ego_pose_token"] for r in rows.values()}
        poses={e["token"]:e for e in records(z,"ego_pose") if e["token"] in need}
    counts=Counter()
    used=set()
    missing=[]
    path=ROOT/"frames.jsonl"
    with path.with_suffix(".tmp").open('w',encoding='utf8') as out:
        for j,scene in enumerate(scenes):
            token=scene['first_sample_token']
            for seq in range(scene['nbr_samples']):
                if token in used or frames[token]['scene_token']!=scene['token']:raise ValueError(token)
                used.add(token)
                obs={}; labels={}
                for agent in range(6):
                    a=rows.get((token,agent,'LIDAR'))
                    b=rows.get((token,agent,'BEV'))
                    if not a and not b:continue
                    if not (a and b) or a['ego_pose_token'] not in poses:
                        missing.append([j,seq,agent]);continue
                    c=calib[a['calibrated_sensor_token']]
                    pose=poses[a['ego_pose_token']]
                    obs[agent]=dict(file=a['filename'],ego_t=pose['translation'],ego_q=pose['rotation'],
                                    sensor_t=c['translation'],sensor_q=c['rotation'])
                    labels[agent]=b['filename']
                if 0 not in obs or len(obs)<3: errors['incomplete_group']+=1
                counts[folds[j]]+=1
                print(json.dumps(dict(scene_index=j,scene=scene['name'],split=folds[j],frame=seq,
                       sample_token=token,raw_timestamp=frames[token]['timestamp'],sensors=obs,
                       offline_labels=labels),separators=(",",":")),file=out)
                if seq==scene["nbr_samples"]-1 and token!=scene["last_sample_token"]:raise ValueError(scene)
                token=frames[token]["next"]
            if token:raise ValueError("long scene")
    if len(used)!=len(frames):raise ValueError("unlinked sample")
    path.with_suffix(".tmp").replace(path)
    report=dict(revision=REV,scenes=len(scenes),split_frames=counts,ordinary_lidar_zip_members=len(lidar),
                bev_zip_members=len(bev),sensor_records=len(rows),exceptions=errors,
                incomplete_agent_pairs=len(missing),examples=missing[:6])
    (ROOT/"catalog.json").write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
    if errors or missing: raise SystemExit("Review catalogue exceptions before use.")

if __name__=="__main__":main()
