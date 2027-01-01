"""python -B -m downlink.evaluate --test ; default is train-only smoke."""
import sys, json, csv, struct, time, zlib, collections
from pathlib import Path
import numpy as np
import cv2
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from .joint_screen import ROOT, load, score, channel, phy
from .action_space import candidates,actions,step

POL={'A':('CPM',(1,2)), 'B':('CPM',(4,)), 'C':('CPM',(1,)),
     'D':('CPM',(2,)), 'E':('P',(1,2)), 'F':('CP',(1,2))}
def full(k,q):
    xy=np.rint(q*20).astype(np.int16)
    xy=xy[np.lexsort((xy[:,1],xy[:,0]))]
    delta=np.diff(xy,axis=0,prepend=[[0,0]]).astype('<i2')
    return struct.pack('>H',k)+zlib.compress(delta.tobytes(),9)

def codec(k,q):
    b=full(k,q)
    xy=np.frombuffer(zlib.decompress(b[2:]),'<i2').reshape(-1,2).cumsum(0)
    assert sorted(map(tuple,xy))==sorted(map(tuple,np.rint(q*20)))
    return b,xy/20

def fit(train):
    X=[];Y=[]
    for s in train:
        for k,o in s['o'].items():
            ch=dict.fromkeys(s['o'],1)
            v=np.array([score(s,ch|{k:j}) for j in [0,1,2,0,4]])
            X.append(o['f'][:6]);Y.append(v-v[0])
    return ExtraTreesRegressor(n_estimators=40,min_samples_leaf=8,random_state=0).fit(X,Y)

def prepare(group,model,levels):
    cache={};obs=[];X=[]
    for s in group:
        for k,o in s['o'].items():
            if k not in cache:
                q=o['raw'];p=q.astype('f')
                (a,b),(w,h),t=cv2.minAreaRect(p)
                hull=np.unique(np.rint(cv2.convexHull(p).reshape(-1,2)*20).astype('>i2'),axis=0)
                wire={}
                if 1 in levels:wire[1]=struct.pack('>HhhHHh',k,*np.rint(np.array([a,b,w,h,t])*100).astype(int))
                if 2 in levels:wire[2]=struct.pack('>HB',k,len(hull))+hull.tobytes()
                if 4 in levels:wire[4]=full(k,q)
                cache[k]=(wire,[len(q),round(w*100)/100,round(h*100)/100,len(hull)],q.mean(0))
            wire,f,pos=cache[k]
            X.append(f+[np.linalg.norm(pos-s['xy']),np.linalg.norm(pos)])
            obs.append(o)
    if obs:
        for o,y in zip(obs,model.predict(X)):o['ET']=y
    return cache

def episode(group,seq,tag,err,model,selector=None):
    pol,levels=POL[tag]
    state=([{} for _ in group],[{} for _ in group])
    out=[];ledger=collections.defaultdict(list)
    for t,(H,G) in enumerate(seq):
        start=time.perf_counter()
        if t==0:cache=prepare(group,model,levels)
        active=any(o['ET'][j]>o['ET'][d.get(k,0)] and j>d.get(k,0)
                   for s,d in zip(group,state[0]) for k,o in s['o'].items() for j in levels)
        act=None
        if active and selector is not None:
            act=selector(group,state,H,err,t,pol)
        elif active:
            slot=candidates(H,None,pol)
            back=(.95,[.95,.1]) if err else (1,[1,1])
            act=max(actions(group,state,slot,pol,True,True,*back,levels),key=lambda x:x[0],default=None)
        wires=[]
        if act:
            _,packets,V,flags=act
            for size,items in packets:
                chunks={}
                for u,k,j,take,left in items:
                    data=cache[k][0][j];off=len(data)-left//8
                    chunks[k,j,off]=struct.pack('>HHH',k*8+j,off,take//8)+data[off:off+take//8]
                wires.append(b''.join(chunks.values()))
        ms=(time.perf_counter()-start)*1000
        r=dict(tag=tag,err=err,sc=group[0]['sc'],fr=group[0]['fr'],slot=t+1,ms=ms,active=int(active))
        r.update(dict.fromkeys('tx mixed split alpha c_sent p_sent c_rx p_rx c_complete p_complete c_try p_try c_fail p_fail split_complete'.split(),0))
        if act:
            assert all(len(w)*8==pkt[0] for w,pkt in zip(wires,packets))
            a=abs(G@V)**2
            priv=a[:,1:].sum(1);sig=a[:,1:].diagonal()
            N=180000*10**(-19.7)
            true=144*np.log2(1+np.stack([a[:,0]/(N+priv),sig/(N+np.maximum(0,priv-sig))],1))
            c=packets[0][0];ok=c<=true[:,0]
            r.update(tx=1,mixed=int(flags[0]),split=int(flags[1]),alpha=float(np.sum(abs(V[:,0])**2)/phy.PT),
                     c_sent=c,p_sent=sum(x[0] for x in packets[1:]),c_try=len(G) if c else 0,c_fail=int(sum(~ok)))
            for idx,(size,items) in enumerate(packets):
                typ='p' if idx else 'c'
                if idx:
                    u=items[0][0];r['p_try']+=1
                    r['p_fail']+=int(not ok[u] or size>true[u,1])
                for u,k,j,take,left in items:
                    if not ok[u] or (idx and size>true[u,1]):continue
                    key=u,k,j
                    r[typ+'_rx']+=take
                    ledger[key].append((typ,take))
                    if take==left:
                        parts=ledger.pop(key)
                        assert sum(b for _,b in parts)==group[u]['o'][k]['c'][j]
                        for m,b in parts:r[m+'_complete']+=b
                        r['split_complete']+=int(len(set(m for m,b in parts))>1)
            state=step(state,(None,packets,true,flags),True)
        r['iou']=np.mean([score(s,d) for s,d in zip(group,state[0])])
        out.append(r)
    for s in group:
        for k,o in s['o'].items():
            assert all(cache[k][0][j]==o['bytes'][j] for j in levels)
    return out

def main():
    test='--test' in sys.argv
    split='test' if test else 'train'
    ids=sorted({s['scene_index'] for s in map(json.loads,(ROOT/'frames.jsonl').open()) if s['split']==split}) if test else [39]
    data=load([('train',i) for i in [15,26,39]]+[(split,i) for i in ids],codec)
    model=fit([s for s in data if s['sc'] not in ids])
    frames=collections.defaultdict(list)
    for s in data:
        if s['sc'] in ids:frames[s['sc'],s['fr']].append(s)
    print('frames',len(frames),flush=True)
    rows=[]
    for ix,(key,g) in enumerate(sorted(frames.items())):
        pairs=list(channel(g,.1,np.random.default_rng([84,*key])))
        for err in [0,.1]:
            seq=[(h if err else v,v) for h,v in pairs]
            for tag in np.roll(list(POL),ix%6):
                rows.extend(episode(g,seq,str(tag),err,model))
    prefix=Path(__file__).with_name('evaluation_'+split)
    with prefix.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary={}
    for err in [0,.1]:
        for tag in POL:
            sub=[r for r in rows if r['tag']==tag and r['err']==err]
            total=lambda k:sum(r[k] for r in sub)
            n=total('tx')
            ms=[r['ms'] for r in sub if r['active']]
            d=dict(iou=total('iou')/len(sub),curve=[np.mean([r['iou'] for r in sub if r['slot']==t]) for t in range(1,6)],
                   active_ms=np.percentile(ms,[50,95]).tolist(),all_ms=np.percentile([r['ms'] for r in sub],[50,95]).tolist(),
                   common_power=total('alpha')/n,private_power=1-total('alpha')/n,idle=1-n/len(sub),
                   mixed_fraction=total('mixed')/n,split_fraction=total('split')/n)
            for k in list(sub[0])[8:-1]:d[k]=total(k)
            for m in 'cp':
                trials=total(m+'_try')
                d[m+'_failure']=total(m+'_fail')/trials if trials else None
            summary[str(err)+tag]=d
            print(err,tag,round(100*d['iou'],3),np.round(d['active_ms'],3),n,total('mixed'),total('split'))
    prefix.with_suffix('.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

