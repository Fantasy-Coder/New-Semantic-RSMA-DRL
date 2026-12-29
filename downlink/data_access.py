"""Retrieve only the ordinary LiDAR ranges of V2X-Sim 2.0. No ML or simulation.
Use Python 3.10+ and curl. All files stay in external/v2x-sim.
"""
from pathlib import Path
import argparse, concurrent.futures, hashlib, itertools, json, os, re, struct, subprocess, time, zipfile, zlib

ROOT = Path(__file__).resolve().parents[1] / "external" / "v2x-sim"
REV = "a4e10459c1820ab21ee12d45fcfc7b169cd1c040"
BASE = "https://huggingface.co/datasets/ai4ce-drive/V2X-Sim-2.0/resolve/" + REV + "/"
# Original central directory positions (ZIP64 for archives 1 and 2).
CD = {1: (21467828074,21474099823), 2: (21468517508,21474145305), 3: (3350353718,3351285243)}
META = {
    "bev.zip": (130461605, "91b2c3762ee89643b795e3e82aaefabb761995a50746c73109e1d97899632c4a"),
    "v2.0.zip": (1465794715, "aa27a5903a8d287c7deaa9b2d74bdba9541b52199717d096c9810c93528413f4"),
    "maps.zip": (723438, "4e6a596e9947f1a60b57960a67e7bc1da1844ca6060f6fe25f34ec13131ba92f")
}
def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda:f.read(1<<20),b""):
            h.update(x)
    return h.hexdigest()

def fetch(name,dest,start,stop,expected=None):
    size=stop-start
    if dest.exists():
        if dest.stat().st_size != size or (expected and checksum(dest)!=expected):
            raise ValueError(f"invalid cached file: {dest}")
        return
    part=dest.with_name(dest.name+".part")
    for attempt in range(6):
        at=part.stat().st_size if part.exists() else 0
        if at==size: break
        if at>size: raise ValueError(part)
        # Require byte ranges. Ignore error bodies rather than appending them.
        args=["curl.exe" if os.name=="nt" else "curl","-fsSL","--connect-timeout","25",
              "--max-time","360","--speed-time","55","--speed-limit","2048",
              "--max-filesize",str(size-at),"-r",f"{start+at}-{stop-1}",BASE+name]
        with part.open("ab") as out:
            subprocess.run(args,stdout=out,check=False)
        if part.stat().st_size==size: break
        time.sleep(2+attempt)
    if part.stat().st_size!=size or (expected and checksum(part)!=expected):
        raise IOError(f"incomplete or invalid download: {part}")
    part.rename(dest)

def segments():
    for n,(cd,total) in CD.items():
        name=f"lidar{n}.zip"
        toc=ROOT/(name+".dir")
        fetch(name,toc,cd,total)
        with zipfile.ZipFile(toc) as z:
            entries=z.infolist()
        # zipfile reports offsets relative to the saved central-directory slice.
        start=None
        rows=[]
        for j,x in enumerate(entries):
            pos=x.header_offset+cd
            end=entries[j+1].header_offset+cd if j+1<len(entries) else cd
            if not re.fullmatch(r"sweeps/LIDAR_TOP_id_[0-5]/scene_\d+_\d+\.pcd\.bin",x.filename):
                if rows: yield name,start,prev,rows
                start=None
                rows=[]
                continue
            if start is None: start=pos
            rows.append((x,pos-start))
            prev=end
            if end-start>=320*1024**2:
                yield name,start,end,rows
                start=None
                rows=[]
        if rows: yield name,start,prev,rows

def decode(f,offset,size,method,crc,nbytes):
    f.seek(offset)
    data=f.read(size)
    if method==8: data=zlib.decompress(data,-15)
    elif method!=0: raise ValueError(method)
    if len(data)!=nbytes or zlib.crc32(data)!=crc:
        raise IOError(f"CRC or length mismatch: {f.name}@{offset}")
    return data

def download_segment(job):
    name,start,stop,entries=job
    path=ROOT/f"{name}.{start}-{stop}.range"
    fetch(name,path,start,stop)
    rows={}
    with path.open("rb") as f:
        for item,pos in entries:
            f.seek(pos)
            h=f.read(30)
            if h[:4]!=b"PK\x03\x04": raise ValueError((path,pos))
            n,k=struct.unpack_from("<HH",h,26)
            if f.read(n).decode("ascii")!=item.filename: raise ValueError(item.filename)
            args=(pos+30+n+k,item.compress_size,item.compress_type,item.CRC,item.file_size)
            decode(f,*args)
            rows[item.filename]=(path.name,*args)
    print(path.name,len(rows),"CRC OK",flush=True)
    return rows

def read_lidar(index,filename):
    """Return ordinary raw sensor bytes for a sample_data.filename key."""
    name,*args=index[filename]
    if Path(name).name!=name or not name.endswith('.range'): raise ValueError(name)
    with (ROOT/name).open("rb") as f: return decode(f,*args)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,choices=(1,2,3),default=2)
    ap.add_argument("--metadata-only",action="store_true")
    a=ap.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    for name,(size,sha) in META.items():
        fetch(name,ROOT/name,0,size,sha)
    if a.metadata_only: return
    jobs=list(segments())
    print("ranges",len(jobs),"bytes",sum(b-a for _,a,b,_ in jobs),flush=True)
    rows={}
    failures=[]
    with concurrent.futures.ThreadPoolExecutor(a.workers) as executor:
        futures={executor.submit(download_segment,j): j[:3] for j in jobs}
        for task in concurrent.futures.as_completed(futures):
            try: rows.update(task.result())
            except Exception as e:
                failures.append((futures[task],str(e)))
                print(failures[-1],flush=True)
    if failures or len(rows)!=47338: raise RuntimeError((failures,len(rows)))
    target=ROOT/"lidar-index.json"
    part=target.with_suffix(".tmp")
    part.write_text(json.dumps(rows,sort_keys=True,separators=(",",":")),encoding="utf8")
    part.replace(target)
    print(len(rows),"raw LiDAR members verified",flush=True)

if __name__=="__main__": main()
