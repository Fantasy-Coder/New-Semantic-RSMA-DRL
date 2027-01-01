"""python -B -m downlink.chain_dev"""
import struct,pickle,json,copy
from collections import Counter,defaultdict
from unittest.mock import patch
import numpy as np,cv2
from scipy.special import ndtri,ndtr
from . import two_stage_dev as p
from .chain_local_dev import local,out
a,d,u=p.a,p.d,p.u
X,Y=np.meshgrid((np.arange(256)+.5)*.25-32,(np.arange(256)+.5)*.25-32,indexing='ij')
valid=(X*X+Y*Y>=9)&(X*X+Y*Y<=900)
C=Counter()
def mask(s,k,j,b):
    assert int.from_bytes(b[:2],'big')==k
    if j==1:
        x,y,w,h,t=np.array(struct.unpack('>hhHHh',b[2:]))/100
        q=cv2.boxPoints(((x,y),(w,h),t))
    else:
        assert len(b)==3+4*b[2]
        q=np.frombuffer(b[3:],'>i2').reshape(-1,2)/20
    T=s['T']
    z=np.vstack([s['o'][k]['local'],q+s['rsu']-T[:2,3]])@T[:2,:2]
    (x,y),(w,h),t=cv2.minAreaRect(z.astype('f'))
    co,si=np.cos(np.deg2rad(t)),np.sin(np.deg2rad(t))
    return np.flatnonzero(valid&(abs(co*(X-x)+si*(Y-y))<=w/2+.125)&(abs(-si*(X-x)+co*(Y-y))<=h/2+.125))

def radio(G,w,n):
    b=[]
    for i,row in enumerate(abs(G@w)**2):
        pc=row[0];pi=row[i+1]
        other=sum(v for j,v in enumerate(row[1:]) if j!=i)
        b.append([pc/(a.NOISE+sum(row[1:])),pi/(a.NOISE+other+pc*1e-4)])
    r=np.array(b)
    sig=np.sqrt(144*(1-(1+r)**-2))/np.log(2)
    cap=144*np.log2(1+r)
    f=np.maximum(0,cap+ndtri(1e-5/n)*sig)
    actual=u.f.fbl_transform(a.ar.rates(G[None],w[None],a.RES)[0,0],n)
    err=float(abs(f-actual).max())
    C['max_bit_error']=max(C['max_bit_error'],err)
    assert err<1e-7,err
    return f,cap,sig

def audit(model,g,local_g,job,policy,ref):
    buf=defaultdict(bytes);done=[{} for _ in g];masks={}; streams=defaultdict(set)
    seen=[];orig=p.episode_lexico_fast
    def episode(*args):
        receive=a.apply
        def trace(st,ledger,act,pol,w,G,t):
            after,led,info=receive(st,ledger,act,pol,w,G,t)
            C['slots']+=1
            if act:
                packets=act[1];raw=a.wire(g,act)
                users={x[0] for _,items,_ in packets for x in items}
                n=(len(users) if raw[0] else 0)+sum(bool(b) for b in raw[1:])
                cap,sh,sig=radio(G,w,n)
                C['active']+=1
                if raw[0] and len(users)<len(g):C['common_subset']+=1
                if raw[0]:
                    C['non_target_pairs']+=sum(len(users-{r for r,key,jj,_,_ in packets[0][1] if (key,jj)==(k,j)}) for k,j in {(x[1],x[2]) for x in packets[0][1]})

                for (size,items,common),wire in zip(packets,raw,strict=True):
                    assert size==8*len(wire)
                    chunks={};i=0
                    while i<len(wire):
                        code,off,z=struct.unpack_from('>HHH',wire,i);i+=6
                        k,j=divmod(code,8)
                        assert j in (1,2) and i+z<=len(wire) and z and (k,j,off) not in chunks
                        if any(x[:2]==(k,j) for x in chunks): C['multi_offset']+=1
                        chunks[k,j,off]=wire[i:i+z];i+=z
                        C['wire_chunks']+=1
                    assert {x[:2] for x in chunks}=={(k,j) for _,k,j,_,_ in items}
                    for r,k,j,_,_ in items:
                        key=r,k,j
                        ok=True
                        for h,bits in [(0,len(raw[0])*8),(1,0 if common else size)]:
                            if not bits:continue
                            prob=float(ndtr((bits-sh[r,h])/sig[r,h])) if sig[r,h]>0 else 1.
                            assert (bits<=cap[r,h])==(prob<=1e-5/n)
                            assert abs(prob-u.actual_bler_bits(sh[r,h],bits))<1e-9
                            if bits>cap[r,h]:
                                C['fail_common' if h==0 else 'fail_private']+=1
                                if not common and not h:C['sic_block']+=1
                                ok=False;break
                        if not ok:continue
                        off=len(buf[key])
                        piece=chunks[k,j,off]
                        streams[key].add(common)
                        b=buf[key]+piece;buf[key]=b
                        total=12 if j==1 else 3+4*b[2] if len(b)>=3 else None
                        assert total is None or len(b)<=total
                        if total!=len(b):
                            C['partial']+=1
                            continue
                        C['box' if j==1 else 'hull']+=1
                        C['joined']+=int(off>0)
                        C['mixed_record']+=int(len(streams[key])>1)
                        assert b==g[r]['o'][k]['bytes'][j]
                        done[r][k]=j
                        masks[key]=mask(local_g[r],k,j,b)
                        assert np.array_equal(masks[key],g[r]['o'][k]['m'][j]),key
            assert done==after[0]
            for r,s in enumerate(g):
                q=s['b'].copy();v=q.copy()
                for k,o in s['o'].items():
                    j=done[r].get(k,0)
                    q[masks[r,k,j] if j else o['m'][0]]=True
                    v[o['m'][after[0][r].get(k,0)]]=True
                assert np.array_equal(q,v)
                C['car_masks']+=1
            seen.append(done.copy())
            return after,led,info
        with patch.object(a,'apply',trace):return orig(*args)
    with patch.object(p,'episode_lexico_fast',episode):
        ep,flags,h=p.run_case(model,(g,a.slots(g)),job,policy)
    del ep['slot_ms']
    assert h==ref['actions'] and ep==ref['ep'] and len(seen)==5

def main():
    assert a.ar.phy.PT==a.PT and a.ar.N==a.NOISE and a.RES==1e-4
    old=p.load(a.OUT/'two_stage_dev/seed0.json.gz')
    ref={(r['ep']['sc'],r['policy']):r for r in old['records'] if r['ep']['fr']==50}
    path=next(path for k,i,path in d.paths() if k=='pair_v2' and i==0)
    assert d.digest(path)==old['sha256']
    job=('K5r','pair_v2',d.network(path),0,5,1)
    model,groups=d.dev()
    tmp=out/'local.tmp'
    data=pickle.loads(tmp.read_bytes()) if tmp.exists() else local()
    for g in groups:
        if g[0]['fr']!=50:continue
        sc=g[0]['sc'];lg=[s for s in data if s['sc']==sc]
        a.encode(model,g);p.f2.encode(model,g)
        for s,l in zip(g,lg,strict=True):
            assert np.array_equal(s['xy'],l['xy']) and np.array_equal(s['b'],l['b'])
            assert s['o'].keys()==l['o'].keys()
            for k,o in s['o'].items():
                for j in (1,2):
                    assert o['bytes'][j]==l['o'][k]['bytes'][j]
                    C['source_records']+=1
        for arm in ['late','early']:audit(model,g,lg,job,arm,ref[sc,arm])
        # Destroy evaluator-only data, retain geometry association and on-line motion.
        blind=copy.deepcopy(g)
        for s in blind:
            s['b']=s['g']=None
            for o in s['o'].values():
                o['m']=None
                o['f']=list(o['f'][:6])+[-9999]
                o['feedback']=None
        with patch.object(p,'reference',lambda grp:[]), patch.object(p,'utility',lambda *args:0.), patch.object(a.ref,'score_std_and_near15',lambda *args:(0.,0.)):
            for arm in ['late','early']:
                ep,flags,h=p.run_case(model,(blind,a.slots(blind)),job,arm)
                assert h==ref[sc,arm]['actions']
                for field in ('req_events','slot_rx','checks','bler'):
                    assert ep[field]==ref[sc,arm]['ep'][field]
                C['blind_slots']+=5
    assert C['slots']==C['blind_slots']==210
    print(C)
    (out/'counts.json').write_text(json.dumps(C,indent=2))
if __name__=='__main__':
    ctx,n,power=d.single()
    with ctx,n,power:main()
