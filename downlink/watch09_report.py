from .watch09 import D,read,store,np,sys,t
ids=read(D.parent/'watch08/summary.json')['all']['ids']
pilot='--pilot' in sys.argv
if pilot:ids=ids[:5]
raw=[r for s in ids for r in read(D/f'scene{s}.json')]
def key(r):return (r['tag'],r['sc'],r['fr'],r['slot'])
def sig(rep):return {key(r):{k:v for k,v in r.items() if k not in ('rep','front','ms')} for r in raw if r['rep']==rep}
z=sig(0)
assert len(z)==len(ids)*300 and z==sig(1)==sig(2)
res={};sc={};hurt=[];removed=[];weak=[]
for i in range(6):
    for name in ('pair','drop'):
        tag=name+str(i)
        v=[r for r in z.values() if r['tag']==tag]
        def total(k):return sum(r['stats'].get(k,0) for r in v)
        active=sum(r['active'] for r in v)
        m=[r['ms'] for r in raw if r['tag']==tag and r['active']]
        sc[tag]=[]
        for s in ids:
            a=[r for r in v if r['sc']==s]
            sc[tag].append([100*np.mean([r[k] for r in a]) for k in ('driving','iou','near')]+[np.mean([r['cars'][r['weak']] for r in a])])
        sc[tag]=np.array(sc[tag])
        both=sum(r['stats'].get('sent_c',0)>0 and r['stats'].get('sent_p',0)>0 for r in v)
        cars=[]
        for s in ids:
            for f in (10,30,50,70,90):
                w=[z[tag,s,f,j] for j in range(1,6)]
                cars.extend(np.mean([r['cars'] for r in w],0))
                if name=='drop':
                    for j,r in enumerate(w):
                        u=r['removed']
                        if u is None:continue
                        diff=np.array([q['cars'][u]-z['pair'+str(i),s,f,q['slot']]['cars'][u] for q in w])
                        removed.append([s,f,i,j,u,diff.tolist()])
                        if diff[j]<-1e-10:hurt.append(diff)
                        break
        res[tag]=[*sc[tag].mean(0),np.percentile(cars,10),sum(r['mode']=='M' for r in v),both,active,100*sum(r['fallback'] for r in v)/active,100*total('eff_p')/(total('eff_p')+total('eff_c')),*np.percentile(m,[50,95]),total('cross_same'),100*total('sent_p')/(total('sent_c')+total('sent_p'))]
for name in ('pair','drop'):
    res[name]=np.mean([res[name+str(i)] for i in range(6)],0).tolist()
    print(name,np.round(res[name],5))
delta=np.array([sc['drop'+str(i)]-sc['pair'+str(i)] for i in range(6)])
d=delta.mean(0);mean=d.mean(0);h=t.ppf(.975,len(ids)-1)*d.std(0,ddof=1)/np.sqrt(len(ids))
res['diff']=dict(mean=mean.tolist(),lo=(mean-h).tolist(),hi=(mean+h).tolist(),seed=delta.mean(1).tolist(),scenes=ids,by_scene=d.tolist())
res['events']=removed
res['recovery']=[len(removed),len(hurt),sum(bool(y[-1]>=-1e-10) for y in hurt),sum(bool(y.sum()>=-1e-10) for y in hurt)]
print('delta',mean,mean-h,mean+h,'seed',delta.mean(1)[:,0],'recovery',res['recovery'])
p=D/('pilot.json' if pilot else 'summary.json')
if p.exists():assert res==read(p)
else:store(p,res)
