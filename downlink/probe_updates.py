"""Read-only CPU inventory. Run from project root: python -B -m downlink.probe_updates"""
import json, zipfile, math, struct, itertools, collections
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from downlink.data_access import ROOT, read_lidar
from downlink.geometry import sensor_pose

def rot(q):
    return Rotation.from_quat([*q[1:],q[0]]).as_matrix()

def load():
    frames=[r for r in map(json.loads, (ROOT/'frames.jsonl').open(encoding='utf8')) if r['split']=='train']
    ids=sorted(set(r['scene_index'] for r in frames))[::10]
    frames=[r for r in frames if r['scene_index'] in ids]
    by={r['sample_token'].encode():[] for r in frames}
    counts=collections.Counter()
    with zipfile.ZipFile(ROOT/'v2.0.zip') as z:
        cats={e['token']:e['name'] for e in json.loads(z.read('v2.0/category.json'))}
        inst={e['token']:e for e in json.loads(z.read('v2.0/instance.json'))}
        with z.open('v2.0/sample_annotation.json') as f:
            assert f.read(2)==b'[\n'
            rem=b''
            while True:
                chunk=f.read(4194304)
                parts=(rem+chunk).split(b'\n},\n')
                rem=parts.pop()
                if not chunk: parts.append(rem.rstrip().removesuffix(b']').rstrip().removesuffix(b'}'))
                for row in parts:
                    key=row.split(b'"instance_token": "',1)[1][:32]
                    counts[key.decode()]+=1
                    sample=row.split(b'"sample_token": "',1)[1][:32]
                    if sample in by: by[sample].append(json.loads(row+b'}'))
                if not chunk:break
    bad={k for k,v in inst.items() if counts[k]!=v['nbr_annotations']}
    print('scenes',ids,'annotations',sum(counts.values()),'bad',len(bad))
    index=json.loads((ROOT/'lidar-index.json').read_text())
    groups=[]
    audit=collections.Counter()
    for row in frames:
        if row['frame']==0:groups.append([])
        elif row['raw_timestamp']-groups[-1][-1][0]!=1:raise ValueError('timestamp gap')
        sensors=row['sensors']
        s=sensors['0']
        T=sensor_pose(s)
        xyz=np.frombuffer(read_lidar(index,s['file']),dtype='<f4').reshape(-1,5)[:,:3]
        tree=cKDTree(xyz)
        valid={}
        n=0
        for a in by[row['sample_token'].encode()]:
            k=a['instance_token']
            if k in bad:continue
            pos=np.array(a['translation'])
            if np.linalg.norm(pos[:2]-T[:2,3])>70:continue
            n+=1
            center=(pos-T[:3,3])@T[:3,:3]
            dims=np.array(a['size'])[[1,0,2]]/2
            ids2=tree.query_ball_point(center,np.linalg.norm(dims))
            R=rot(a['rotation'])
            pts=(xyz[ids2]-center)@(T[:3,:3].T@R)
            hits=int(np.all(abs(pts)<=dims,axis=1).sum())
            audit[(hits>0,a['num_lidar_pts'][0]>0)]+=1
            if not hits:continue
            assert k not in valid
            yaw=math.degrees(math.atan2(R[1,0],R[0,0]))
            valid[k]=(complex(*(pos[:2]-T[:2,3])),yaw,a['token'],a['prev'],a['next'],cats[inst[k]['category_token']],hits)
        cars=[]
        for i,obs in sensors.items():
            if i=='0':continue
            o=sensor_pose(obs)
            cars.append((complex(*(o[:2,3]-T[:2,3])),complex(*o[:2,0])))
        groups[-1].append((row['raw_timestamp'],valid,n,cars))
    print('point crosscheck',audit)
    return groups

def ang(a,b):
    return abs((a-b+180)%360-180)

def linked(x,y):
    return x[4]==y[2] and y[3]==x[2]

def velocity(prev,cur,k):
    if k in prev and linked(prev[k],cur[k]):
        return (cur[k][0]-prev[k][0])*5
    return 0j

def quant(x):
    return complex(round(x.real*100),round(x.imag*100))*.01

def pair(x):
    return round(x.real*100),round(x.imag*100)

def pct(a):
    return np.round(np.percentile(a,[10,50,90],axis=0),4).tolist()

def motion(groups):
    nums=[];errors=[];classes=collections.Counter();states=collections.Counter()
    for g in groups:
        for i,(_,obs,n,cars) in enumerate(g):
            classes.update(r[5] for r in obs.values())
            cont=0
            if i>0:
                prev=g[i-1][1]
                for k,x in obs.items():
                    if k not in prev or not linked(prev[k],x):continue
                    cont+=1
                    if i+2>=len(g):continue
                    a,b=g[i+1][1].get(k),g[i+2][1].get(k)
                    if not a or not b or not linked(x,a) or not linked(a,b):continue
                    v=velocity(prev,obs,k)
                    err=[abs(x[0]+.2*v-a[0]),ang(x[1],a[1]),abs(x[0]+.4*v-b[0]),ang(x[1],b[1])]
                    errors.append(err)
                    speeds=[abs(v),abs(a[0]-x[0])*5,abs(b[0]-a[0])*5]
                    typ='stationary' if max(speeds)<.2 else 'turn' if max(err[1],err[3])>=5 else 'changing' if max(speeds)-min(speeds)>=.5 else 'steady'
                    states[typ]+=1
            nums.append([n,len(obs),sum(r[6]>=5 for r in obs.values()),cont])
    print('counts',pct(nums),classes,'frames',len(nums))
    print('CV',pct(errors),len(errors),states,'mean',np.mean(errors,0))

def ledger(groups,mode,scale=1):
    costs=[];err=[];links=[];union=[];first=[]; setsizes=[]
    for g in groups:
        cache={}
        ids={}
        prev={}
        for t,(_,obs,n,cars) in enumerate(g):
            gone=set(cache)-set(obs)
            payload=bytearray()
            if mode!='full':
                for k in sorted(gone):payload+=struct.pack('>H',ids[k])
            for k in gone:del cache[k]
            sent=set()
            for k,x in obs.items():
                idx=ids.setdefault(k,len(ids))
                p=quant(x[0]);v=quant(velocity(prev,obs,k));y=round(x[1]*100)/100
                if k in cache:
                    op,ov,oy=cache[k]
                    op+=ov*.2
                    mask=int(abs(op-p)>.25*scale)+2*int(abs(ov-v)>.5*scale)+4*int(ang(oy,y)>5*scale)
                    if not linked(prev[k],x):mask=7
                else:mask=7
                if mode=='full' or (mask and mode=='object'):mask=7
                if mask:
                    sent.add(k)
                    payload+=struct.pack('>H',idx)
                    if mode=='field':payload+=bytes([mask])
                    if mask==7:payload+=bytes([['vehicle.car','vehicle.bicycle','vehicle.motorcycle','vehicle.emergency.police'].index(x[5])])
                    if mask&1:payload+=struct.pack('>hh',*pair(p));op=p
                    if mask&2:payload+=struct.pack('>hh',*pair(v));ov=v
                    if mask&4:payload+=struct.pack('>h',round(y*100));oy=y
                cache[k]=(op,ov,oy)
                err.append(abs(op-x[0]))
            prev=obs
            packet=struct.pack('>HBB',t,len(sent),len(gone) if mode!='full' else 0)+payload if payload or mode=='full' else b''
            if not t:first.append(len(packet)*8);continue
            costs.append([len(sent),len(gone),8*len(packet)])
            if mode!='object' or scale!=1:continue
            def need(car):
                p,h=car
                result=set()
                for k in sent:
                    z=(obs[k][0]-p)*h.conjugate()
                    if 2.5<abs(z)<=50 and (z.real>=abs(z)*.5 or (-10<=z.real<=10 and abs(z.imag)<=5)):result.add(k)
                return result
            sets=[need(c) for c in cars]
            setsizes.extend(map(len,sets))
            for a,b in itertools.combinations(sets,2):
                if a|b:links.append(len(a&b)/len(a|b))
            u=set.union(*sets)
            union.append([len(u),sum(sum(k in s for s in sets)>1 for k in u),len(set.intersection(*sets)),sum(map(len,sets)),len(sets)*(len(sets)-1)//2])
    bits=np.array(costs)[:,2]
    print(mode,scale,'P',pct(costs),'mean',np.mean(bits),'<=1813',np.mean(bits<=1813),'<=1000',np.mean(bits<=1000),'first',pct(first),'pos err',pct(err),np.mean(err))
    if union:print('overlap',pct(links),len(links),np.mean(links),'sets',pct(setsizes),len(setsizes),'union/shared/all/sum/pairs',pct(union),np.sum(union,axis=0))

if __name__=='__main__':
    groups=load()
    motion(groups)
    ledger(groups,'full')
    for factor in (.5,1,2):
        for mode in ('object','field'):ledger(groups,mode,factor)
