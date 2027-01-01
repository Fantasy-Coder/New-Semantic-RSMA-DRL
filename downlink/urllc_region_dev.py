"""Offline dev records only. python -B -m downlink.urllc_region_dev"""
from pathlib import Path
import gzip,json,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent/'audit'
out=root/'urllc_region_dev'
out.mkdir(exist_ok=True)
sha={}
def read(path):
    b=(root/path).read_bytes()
    sha[path]=hashlib.sha256(b).hexdigest()
    return json.loads(gzip.decompress(b))
arms=['late','early','fast_common','fast_heur']
ref={}
for s in range(6):
    data=read(f'two_stage_dev/seed{s}.json.gz')
    for r in data['records']:
        e=r['ep'];k=(s,r['policy'],e['sc'],e['fr'])
        assert e['arm']=='FF' and e['seed']==s and k not in ref
        ref[k]=e
assert len(ref)==2520 and len(set(k[2] for k in ref))==21
def calc(items):
    count=np.zeros(5,int); risk=mx=0.
    for e,m in items:
        costs=np.cumsum([c+p for _,c,_,_,p,_,_ in e['bler']])
        for nc,c,mc,np_,p,mp,gt in e['bler']:
            assert gt==0 and c+p<=1.000001e-5
            mx=max(mx,mc,mp)
        for ev in e['req_events']:
            t=ev['first_done_t']
            if t is not None and t<m:
                i=0;risk+=costs[t]
            elif t is not None:i=1
            elif any(x<m for x in ev['decode_fail_in_t']):i=2
            elif any(x<m for x in ev['partial_in_t']):i=3
            elif any(x<m for x in ev['attempted_in_t']):i=2
            else:i=4
            count[i]+=1
    n=int(count.sum())
    assert n in (1434,8604)
    return dict(count=count.tolist(),rate=100*count[0]/n,proxy_lower=100*(count[0]-risk)/n,
                residual=risk/n,max_pass=mx)
air={}
for arm in arms:
    air[arm]=[[calc((e,m) for (s,a,_,_),e in ref.items() if a==arm and seed in (s,6)) for m in range(1,6)] for seed in range(7)]
assert [1434-x[1]['count'][0] for x in air['early'][:6]]==[12,14,11,12,16,9]
acks=[0,.2,.5]
cpu=[]
for i in range(5):
    r=read(f'joint_speed_dev/round{i}.json.gz')
    assert r['reference']==sha['two_stage_dev/seed0.json.gz']
    runs={}
    for a in arms:
        for v in (False,True):
            pairs=[(ref[0,k,sc,fr],np.cumsum(ms)) for sc,fr,k,opt,ms in r['rows'] if k==a and opt==v]
            assert len(pairs)==105
            runs[a+str(int(v))]=dict(q=np.percentile([c for e,c in pairs],[50,95],axis=0).tolist(),
              ack=[calc((e,int(np.sum(c+np.arange(1,6)+np.arange(5)*ack<=10))) for e,c in pairs) for ack in acks])
    cpu.append(runs)
assert [r['early1']['ack'][0]['count'][0] for r in cpu]==[1381,1373,1407,1406,1383]
q=np.median([r['early1']['q'] for r in cpu],axis=0)
(out/'summary.json').write_text(json.dumps(dict(air=air,cpu=cpu,acks=acks,sha=sha),indent=2))
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,'axes.linewidth':.7,'lines.linewidth':1.45})
fig,ax=plt.subplots(1,2,figsize=(7.15,3.06),layout='constrained')
blue,red,green='#005988','#B44212','#006B51'
m=np.arange(1,6)
for a in ax:
    a.grid(axis='y',color='.86',linewidth=.5);a.set_axisbelow(True)
for ack,color,ls in zip(acks,[blue,red,green],['-','--',':']):
    x=[1.65,(7-2*ack)/3,(8-ack)/2,4.25]
    y=[100-air['early'][6][t-1]['proxy_lower'] for t in (3,3,2,1)]
    ax[0].step(x,y,where='pre',color=color,ls=ls,label=f'ACK {ack:g} ms')
    ax[1].plot(m,10-m-(m-1)*ack,ls=ls,color=color,label=f'ACK {ack:g} ms')
ax[0].axhline(1,color='.25',lw=.9,ls='-.')
ax[0].set(yscale='log',ylim=(.000004,60),xlim=(1.65,4.25),xlabel='Fixed processing time per slot (ms)\n(a)',ylabel='Deadline violation proxy bound (%)')
ax[0].text(1.79,3,'1% limit');ax[0].text(2.62,.17,'2 slots');ax[0].text(1.69,.0004,'3 slots',rotation=90)
ax[0].legend(frameon=False,loc='lower right',fontsize=8)
for y,ls,label in zip(q,['-','--'],['CPU P50','CPU P95']):
    ax[1].plot(m,y,color='black',ls=ls,label=label,lw=1.15)
ax[1].set(xticks=m,xlabel='Completed air slots\n(b)',ylabel='Cumulative processing time (ms)',ylim=(0,max(q[1])+2))
ax[1].legend(frameon=False,ncol=2,fontsize=7.6,loc='upper left')
for ext in ['pdf','png']:fig.savefig(out/f'region.{ext}',dpi=600)
fig.savefig(out/'preview.png',dpi=115)
for a in arms:print(a,[round(v['rate'],4) for v in air[a][6]])
print(air['early'][6][:3],q)
for a in arms:
    for v in '01':
        x=np.array([[e['rate'] for e in r[a+v]['ack']] for r in cpu])
        print(a+v,x.mean(0),x.min(0))
