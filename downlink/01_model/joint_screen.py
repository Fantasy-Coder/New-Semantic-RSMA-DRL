"""CPU screen, train split only. python -B -m downlink.joint_screen"""
import cv2,io,struct,time,itertools,json,zipfile
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesRegressor
from downlink.probe_graded_budget import ROOT,read_lidar,sensor_pose,rot,load_annotations_for_tokens,EVAL_SCENES,FRAME_LIST
from downlink import probe_stage4_rsma as phy

def load(extra=None,codec=None):
    bev=zipfile.ZipFile(ROOT/'bev.zip')
    data=[]
    frames=[r for r in map(json.loads,(ROOT/'frames.jsonl').open()) if (r['split'],r['scene_index']) in (extra if extra is not None else [('train',i) for i in EVAL_SCENES]) and r['frame'] in FRAME_LIST]
    by,bad=load_annotations_for_tokens([r['sample_token'] for r in frames])
    index=json.loads((ROOT/'lidar-index.json').read_text())
    for r in frames:
        if r['frame'] not in [10,30,50,70,90]:continue
        def cloud(s):
            T=sensor_pose(s)
            p=np.frombuffer(read_lidar(index,s['file']),'<f4').reshape(-1,5)[:,:3]
            w=p@T[:3,:3].T+T[:3,3]
            return T,w,cKDTree(w)
        rs=cloud(r['sensors']['0'])
        ann=[]
        for a in by[r['sample_token'].encode()]:
            if a['instance_token'] in bad:continue
            p=np.array(a['translation']);d=np.array(a['size'])[[1,0,2]]/2;R=rot(a['rotation'])
            if np.linalg.norm(p[:2]-rs[0][:2,3])>120:continue
            def hits(c,p=p,d=d,R=R):
                q=c[1][c[2].query_ball_point(p,np.linalg.norm(d))]
                return q[(abs((q-p)@R)<=d).all(1),:2]
            h=hits(rs) if np.linalg.norm(p[:2]-rs[0][:2,3])<=70 else np.empty((0,2))
            ann.append((p,d,R,h,hits))
        for i,s in r['sensors'].items():
            if i=='0':continue
            car=cloud(s);T=car[0]
            off=T[:2,3]  # Vehicle pose is defined even without nearby annotations.
            gt=np.rot90(np.load(io.BytesIO(bev.read(r['offline_labels'][i])))['arr_0']==10,2)
            x,y=np.meshgrid((np.arange(256)+.5)*.25-32,(np.arange(256)+.5)*.25-32,indexing='ij')
            valid=(x*x+y*y>=9)&(x*x+y*y<=30**2)
            objs={};base=np.zeros_like(valid)
            for oid,(p,d,R,h,hits) in enumerate(ann):
                pred=np.zeros((5,256,256),bool)
                if not 2.5<np.linalg.norm(p[:2]-T[:2,3])<36:continue
                l=hits(car)
                l=l-off
                def rect(q):
                    return cv2.minAreaRect(q.astype('f'))
                def draw(j,q):
                    if len(q)<3:return
                    (a,b),(w,v),t=rect(q@T[:2,:2])
                    c=np.cos(np.deg2rad(t));u=np.sin(np.deg2rad(t))
                    X=x-a;Y=y-b
                    pred[j]|=(abs(c*X+u*Y)<=w/2+.125)&(abs(-u*X+c*Y)<=v/2+.125)
                draw(0,l)
                if len(h)<3:
                    base|=pred[0]
                    continue
                rsu=rs[0][:2,3]
                raw=h-rsu
                (a,b),(w,v),t=rect(raw)
                packet=struct.pack('>HhhHHh',oid,*np.rint(np.array([a,b,w,v,t])*100).astype(int))
                a,b,w,v,t=np.array(struct.unpack('>HhhHHh',packet)[1:])/100
                box=cv2.boxPoints(((a,b),(w,v),t))+rsu-off
                hp=cv2.convexHull(raw.astype('f')).reshape(-1,2)
                hp=np.unique(np.rint(hp*20).astype('>i2'),axis=0)
                wire=struct.pack('>HB',oid,len(hp))+hp.tobytes()
                hull=np.frombuffer(wire[3:],'>i2').reshape(-1,2)/20+rsu-off
                for j,q in enumerate([box,hull,cv2.boxPoints(rect(hull))],1):
                    draw(j,np.vstack([l,q]))
                f=[len(h),w,v,len(hp),np.linalg.norm(raw.mean(0)+rsu-off),np.linalg.norm(raw.mean(0)),len(l)]
                objs[oid]=dict(m=[np.flatnonzero(m&valid) for m in pred],f=f,c=[0,96,len(wire)*8])
                if codec:
                    payload,decoded=codec(oid,raw)
                    draw(4,np.vstack([l,decoded+rsu-off]))
                    objs[oid]['m'][4]=np.flatnonzero(pred[4]&valid)
                    objs[oid]['c'] += [0,len(payload)*8]
                    objs[oid]['raw']=raw
                    objs[oid]['bytes']={1:packet,2:wire,4:payload}
            data.append(dict(sc=r['scene_index'],fr=r['frame'],xy=off-rs[0][:2,3],g=(gt&valid).ravel(),b=(base&valid).ravel(),o=objs))
    return data

def score(s,ch):
    q=s['b'].copy()
    for k,o in s['o'].items():q[o['m'][ch.get(k,0)]]=True
    return (q&s['g']).sum()/max(1,(q|s['g']).sum())

def choose(s,B,mode):
    opts=[]
    for k,o in s['o'].items():
        for j in ([1] if mode in ('nearB','ETB') else [2] if mode in ('nearH','ETH') else [1,2]):
            val=-o['f'][4] if mode.startswith('near') else o[mode if mode in ('feedback','truth') else 'ET'][j]/o['c'][j]
            if mode.startswith('near') or val>0:opts.append((-val,k,j))
    ch={}
    for _,k,j in sorted(opts):
        if k not in ch and s['o'][k]['c'][j]<=B:
            ch[k]=j
            B-=s['o'][k]['c'][j]
    if mode in ('ET','feedback','truth'):
        upgrades=[]
        for k,j in ch.items():
            o=s['o'][k]
            diff=o['c'][2]-96
            gain=o[mode][2]-o[mode][1]
            if j==1 and gain>0:upgrades.append((-gain/max(diff,1),k,diff))
        for _,k,d in sorted(upgrades):
            if d<=B:
                ch[k]=2
                B-=d
    return ch

def learn(data):
    for s in data:
        ch=dict.fromkeys(s['o'],1)
        for k,o in s['o'].items():
            vals=np.array([score(s,ch|{k:j}) for j in range(3)])
            o['truth']=vals-vals[0]
    for sc in EVAL_SCENES:
        # Keep radio evaluation scenes out of calibration and fitting
        tr=[o for s in data if s['sc'] in EVAL_SCENES[:3] and s['sc']!=sc for o in s['o'].values()]
        va=[o for s in data if s['sc']==sc for o in s['o'].values()]
        for key,n in [('ET',6),('feedback',7)]:
            reg=ExtraTreesRegressor(n_estimators=40,min_samples_leaf=8,random_state=0)
            reg.fit([o['f'][:n] for o in tr],[o['truth'] for o in tr])
            for o,y in zip(va,reg.predict([o['f'][:n] for o in va])):o[key]=y
    ev=[s for s in data if s['sc'] in EVAL_SCENES[3:]]
    print('N',len(ev),'local box hull refit', [round(np.mean([score(s,dict.fromkeys(s['o'],j)) for s in ev]),5) for j in range(4)])
    for B in (500,1000,2000,4000):
        print(B,{m:round(np.mean([score(s,choose(s,B,m)) for s in ev]),5) for m in ('nearB','nearH','ETB','ETH','ET','feedback','truth')})
    return [[s for s in data if (s['sc'],s['fr'])==k] for k in sorted(set((s['sc'],s['fr']) for s in data))]

def channel(group,err,rng):
    xy=np.array([s['xy'] for s in group])
    a=np.array([phy.steering(np.arctan2(y,x)) for x,y in xy])*2
    g=np.array([10**(-phy.pl_umi_db(np.linalg.norm(p),True)/20) for p in xy])[:,None]
    def noise():return (rng.standard_normal(a.shape)+1j*rng.standard_normal(a.shape))/np.sqrt(2)
    z=noise()
    for _ in range(5):
        z=.98*z+np.sqrt(1-.98**2)*noise()
        h=g*(2*a+z)/np.sqrt(5)
        yield np.sqrt(1-err)*h+np.sqrt(err)*g*noise(),h

def candidates(H,G):
    n=len(H);bw=180000
    N=bw*10**((-174+7-30)/10)
    beams=[];types=[];sets=[]
    for alpha in [1,0,.25,.5,.75]:
        for mask in ([0] if alpha==1 else range(1,2**n)):
            ids=[i for i in range(n) if mask>>i&1]
            W=np.zeros((4,n+1),complex)
            if ids:
                p=phy.PT*(1-alpha)
                W[:,np.add(ids,1)]=np.array(phy.build_rzf(H[ids],p,N)).T*np.sqrt(p/len(ids))
            if alpha:W[:,0]=phy.best_common_beam(H,list(W[:,1:].T),N)*np.sqrt(phy.PT*alpha)
            assert np.isclose((abs(W)**2).sum(),phy.PT)
            beams.append(W);sets.append(ids);types.append('C' if alpha==1 else 'P' if not alpha else 'M')
    def rates(h):
        r=abs(h@np.array(beams))**2
        private=r[:,:,1:].sum(2)
        sig=np.diagonal(r[:,:,1:],axis1=1,axis2=2)
        return .8*bw*.001*np.log2(1+np.concatenate([r[:,:,:1]/(N+private[:,:,None]),(sig/(N+np.maximum(private-sig,0)))[:,:,None]],2))
    return list(zip(types,sets,rates(H),rates(G)))

def run(group,seq,policy,bc,bp):
    # One ordered byte stream per receiver. Common prefix fragments may
    # serve several receivers with identical record and offset.
    pending=[];done=[{} for s in group]
    for s in group:
        d={}
        for k,j in choose(s,2000,'ET').items():
            o=s['o'][k];d[k,j]=(o['c'][j],o['ET'][j]/o['c'][j])
        pending.append(d)
    trace=[];modes=[];times=[]
    for slot in seq:
        t=time.perf_counter()
        common={}
        for i,d in enumerate(pending):
            for key,(left,g) in d.items():
                common.setdefault((key,left),[]).append((i,g))
        if not common:
            trace.append(trace[-1] if trace else np.mean([score(s,{}) for s in group]))
            continue
        order=sorted(common,key=lambda k:-sum(g for i,g in common[k]))
        best=None
        for typ,ids,e,a in slot:
            if typ not in policy:continue
            if any(not pending[i] for i in ids):continue
            cap=int(e[:,0].min()*bc)//8*8 if typ!='P' else 0
            packets=[];gain=0;reserved=set()
            for i in [-1]+ids:
                room=cap if i<0 else int(e[i,1]*bp)//8*8
                start=room;items=[]
                stream=order if i<0 else sorted(pending[i].items(),key=lambda p:-p[1][1])
                for key,info in stream:
                    if room<=48:break
                    if i<0:left=info;users=common[key,left]
                    else:
                        if (i,key) in reserved:continue
                        left,g=info;users=[(i,g)]
                    take=min(room-48,left)
                    room-=48+take
                    for u,g in users:
                        items.append((u,key,take));gain+=take*g
                        reserved.add((u,key))
                packets.append((start-room,items))
            if (typ!='P' and not packets[0][0]) or any(not b for b,_ in packets[1:]):continue
            if best is None or gain>best[0]:best=gain,packets,a,typ
        times.append((time.perf_counter()-t)*1000)
        if best:
            _,packets,a,typ=best;modes.append(typ)
            for idx,(b,items) in enumerate(packets):
                for u,key,take in items:
                    if packets[0][0]>a[u,0] or (idx and b>a[u,1]):continue
                    left,g=pending[u][key]
                    if left==take:
                        del pending[u][key];done[u][key[0]]=key[1]
                    else:pending[u][key]=left-take,g
        trace.append(np.mean([score(s,ch) for s,ch in zip(group,done)]))
    return np.array(trace),modes,times

def main():
    groups=learn(load())
    for err in [0,.10]:
        rng=np.random.default_rng(84)
        blocks=[]
        for group in groups:
            seq=[candidates(h,g) for h,g in channel(group,err,rng)]
            blocks.append((group,seq))
        train=[b for b in blocks if b[0][0]['sc'] in EVAL_SCENES[:3]]
        test=[b for b in blocks if b[0][0]['sc'] in EVAL_SCENES[3:]]
        def calibrate(m):
            return max(([1.] if not err else [.05,.1,.15,.2,.25,.5,.75,.95,1.]),key=lambda f:np.mean([run(*b,m,f,f)[0] for b in train]))
        bc,bp=calibrate('C'),calibrate('P')
        print('err/backoff',err,bc,bp)
        for pol in ['C','P','CP','CPM']:
            rows=[run(*b,pol,bc,bp) for b in test]
            tr=np.array([r[0] for r in rows])
            modes=sum((r[1] for r in rows),[])
            print(pol,'IoU%',np.round(100*tr.mean(0),3),'avg',round(100*tr.mean(),3),'mixed',modes.count('M'),len(modes),'packing ms',np.round(np.percentile(sum((r[2] for r in rows),[]),[50,95]),3))
if __name__=='__main__':main()


