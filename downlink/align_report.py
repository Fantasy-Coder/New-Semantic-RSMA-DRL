import json,numpy as np
from scipy.stats import t
from pathlib import Path
D=Path(__file__).parent/'audit/align_dev'
rows=json.loads((D/'rows.json').read_text())
data=[]
for r in rows:
 if not r['car']:continue
 n,ids,anyrec,rec,b,l=np.sum(r['car'],0)
 assert ids>=anyrec>=rec and b>=l
 a,y,p,_=r['net'];m,z,q,_=r['math']
 data.append([r['sc'],r['t'],r['n'],r['i'],n,ids,anyrec,rec,b,l,(ids-rec)/n,(b-l)/l,z-y,max(z-y,0),int(m!=a),q-p,int(m=='M' and a=='C'),int(m=='M' and a=='C' and z-y>1e-9)])
d=np.array(data)
out=[]
def show(*args):out.append(' '.join(map(str,args)))
show('slot rows targets id% any% first% inputBits firstBits loadOver% math-net positivePart modeDiff% MtoC beneficialMtoC')
for j in [1,2,3,4,5,0,6]:
 v=d[d[:,1]==j] if 1<=j<=5 else d[d[:,1]<=3] if j==0 else d
 n,a,b,c,e,f=v[:,4:10].sum(0)
 show(j,len(v),int(n),*np.round([100*a/n,100*b/n,100*c/n,e/len(v),f/len(v),100*(e/f-1),*v[:,12:14].mean(0),100*v[:,14].mean(),*v[:,16:18].sum(0)],5))
show('early active slots, adjusted difference per +10pp of overlap gap / load excess. scene clustered t CI')
for subset in [d[d[:,1]<=3],d]:
 s,j,n,i,count,ids,anyrec,rec,b,l,x,w,*_=subset.T
 X=np.stack([np.ones(len(j)),*(j==k for k in range(2,int(max(j))+1)),n==4,n==5,i==1,i==2,np.log(count),np.log(l),10*x,10*w],1)
 show('rows',len(j),'zero overlap gap / zero load gap',sum(x==0),sum(w==0),'percentiles',np.round(np.percentile([x,w],[25,50,75],axis=1)*100,2).tolist())
 for lab,y in zip(['netLoss','positiveLoss','modeDiff','predLoss','MtoC','beneficialMtoC'],subset[:,12:].T):
    if lab in ['modeDiff','MtoC','beneficialMtoC']:y=y*100
    inv=np.linalg.pinv(X.T@X);coef=inv@X.T@y
    u=X*(y-X@coef)[:,None]
    g=np.stack([u[s==k].sum(0) for k in np.unique(s)])
    G=len(g);N,P=X.shape
    half=t.ppf(.975,G-1)*np.sqrt(np.diag(inv@g.T@g@inv)*G/(G-1)*(N-1)/(N-P))
    show(lab,np.round(np.stack([coef,coef-half,coef+half],1)[-2:],5).tolist())
print(*out,sep='\n')
(D/'report.txt').write_text('\n'.join(out))
from collections import defaultdict
z=defaultdict(list)
for r in rows:
    if r['car'] and r['t']<=3:
        a,b=r['math'],r['net']
        z[a[0]+b[0]].append(a[1]-b[1])
s=['math/net, count, net sum, positive sum, wins']
for k,v in sorted(z.items()):
    s.append(f'{k} {len(v)} {sum(v):.6f} {sum(max(0,x) for x in v):.6f} {sum(x>1e-9 for x in v)}')
(D/'modes.txt').write_text('\n'.join(s))
