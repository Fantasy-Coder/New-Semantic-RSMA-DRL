import json,zipfile,hashlib
from pathlib import Path
D=Path('downlink/audit/watch04');D.mkdir(exist_ok=True)
B=Path('external/v2x-sim')
ids=json.loads((D.parent/'watch01/split.json').read_text())['outside_current']
order=sorted(ids,key=lambda i:hashlib.sha256(f'watch04:{i}'.encode()).hexdigest())
frames={(r['scene_index'],r['frame']):r for r in map(json.loads,(B/'frames.jsonl').open()) if r['split']=='train'}
idx=json.loads((B/'lidar-index.json').read_text());bev=set(zipfile.ZipFile(B/'bev.zip').namelist())
bad=[]
for i in order:
 for t in (10,30,50,70,90):
    r=frames[i,t];prev=frames[i,t-1]
    if not (set(r['sensors'])==set(prev['sensors']) and r['raw_timestamp']==prev['raw_timestamp']+1 and 2<=len(r['sensors'])<=6):bad.append((i,t,'metadata'))
    for k,s in r['sensors'].items():
        item=idx.get(s['file'])
        if not item or not (B/item[0]).exists() or (B/item[0]).stat().st_size<item[1]+item[2]:bad.append((i,t,k,'lidar'))
        if k!='0' and r['offline_labels'][k] not in bev:bad.append((i,t,k,'bev'))
print(order[:5],len(bad),bad[:5])
files=[D.parent/x/f'{k}{i}.pt' for i in range(6) for k,x in [('bc','bc_hppo' if i<3 else 'watch03'),('pair','paired_ppo' if i<3 else 'watch03')]]
plan=dict(order=order,issues=bad,weights={str(f.relative_to(D.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
p=D/'plan.json'
if p.exists():assert json.loads(p.read_text())==plan
else:p.write_text(json.dumps(plan,indent=2))
