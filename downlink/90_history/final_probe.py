"""Paired five-slot diagnostic. Frozen backoffs from open_budget."""
import numpy as np
import time
from downlink.joint_screen import load,learn,EVAL_SCENES,channel,phy,score
from downlink.open_budget import options,HEADER
def candidates(H,G,policy='CPM'):
    n=len(H);bw=180000
    N=bw*10**((-174+7-30)/10)
    beams=[];types=[];sets=[];variants=[]
    for alpha in [1,0,.25,.5,.75]:
        for mask in ([0] if alpha==1 else range(1,2**n)):
            if ('C' if alpha==1 else 'P' if not alpha else 'M') not in policy:continue
            ids=[i for i in range(n) if mask>>i&1]
            W=np.zeros((4,n+1),complex)
            if ids:
                p=phy.PT*(1-alpha)
                W[:,np.add(ids,1)]=np.array(phy.build_rzf(H[ids],p,N)).T*np.sqrt(p/len(ids))
            for fav in [-1]+(ids if len(ids)>1 else []):
                V=W.copy()
                if fav>=0:
                    V[:,1:]*=np.sqrt(len(ids)/(len(ids)+1))
                    V[:,fav+1]*=np.sqrt(2)
                if alpha:V[:,0]=phy.best_common_beam(H,list(V[:,1:].T),N)*np.sqrt(phy.PT*alpha)
                assert np.isclose((abs(V)**2).sum(),phy.PT)
                variants.append(fav>=0)
                beams.append(V);sets.append(ids);types.append('C' if alpha==1 else 'P' if not alpha else 'M')
    def rates(h):
        r=abs(h@np.array(beams))**2
        private=r[:,:,1:].sum(2)
        sig=np.diagonal(r[:,:,1:],axis1=1,axis2=2)
        return .8*bw*.001*np.log2(1+np.concatenate([r[:,:,:1]/(N+private[:,:,None]),(sig/(N+np.maximum(private-sig,0)))[:,:,None]],2))
    if G is None:
        return list(zip(types,sets,rates(H),beams,variants))
    return list(zip(types,sets,rates(H),rates(G),variants))

def actions(group,state,slot,pol,split,power,bc,bp,levels=(1,2)):
    done,parts=state
    orders=options(group,done,parts,levels)
    for mode,ids,e,a,var in slot:
        if mode not in pol or (var and not power) or any(not orders[i+1] for i in ids):continue
        used={}; packets=[];gain=progress=0.;joint=False
        for i in [-1]+ids:
            cap=e[:,0].min()*bc if i<0 else e[i,1]*bp[int(len(ids)>1)]
            room=start=int(cap)//8*8
            items=[]
            for (k,j,left),users in orders[i+1]:
                if room<=HEADER:break
                if i<0:
                    users=[(u,g) for u,g in users if (u,k) not in used]
                    if not users:continue
                # Private suffix follows a common prefix only after successful SIC.
                prior=used.get((i,k))
                if prior:
                    if not split or prior[0]!=j or prior[1]>=left:continue
                    left-=prior[1]
                    joint=True
                take=min(left,room-HEADER)
                room-=HEADER+take
                for u,g in users:
                    used[u,k]=(j,take)
                    items.append((u,k,j,take,left))
                    if take==left:gain+=g
                    else:progress+=take
            if not items and (i>=0 or mode!='P'):break
            packets.append((start-room,items))
        else:
            yield (gain,progress),packets,a,(mode=='M',joint,var)

def step(state,act,actual):
    done,parts=([x.copy() for x in vec] for vec in state)
    _,packets,a,_=act
    for idx,(size,items) in enumerate(packets):
        for u,k,j,take,left in items:
            if actual and (packets[0][0]>a[u,0] or (idx and size>a[u,1])):continue
            if take==left:done[u][k]=j
            else:parts[u][k,j]=parts[u].get((k,j),0)+take
    return done,parts

def run(group,seq,params,look):
    state=([{} for s in group],[{} for s in group])
    trace=[];counts=np.zeros(3);times=[]
    def quality(st):return np.mean([score(s,c) for s,c in zip(group,st[0])])
    for t,slot in enumerate(seq):
        start=time.perf_counter()
        acts=sorted(actions(group,state,slot,*params),key=lambda x:x[0],reverse=True)
        if acts:
            best=acts[0]
            if look and t+1<len(seq):
                def value(act):
                    nxt=step(state,act,look==2)
                    future=seq[t+1] if look==2 else slot
                    choices=actions(group,nxt,future,*params)
                    if look==1:
                        return 2*act[0][0]+max((x[0][0] for x in choices),default=0)
                    # Privileged reference, true IoU and actual decoding for shortlist.
                    q=quality(nxt)
                    shortlist=sorted(choices,key=lambda x:x[0],reverse=True)[:4]
                    return q+max((quality(step(nxt,x,True)) for x in shortlist),default=q)
                best=max(acts[:4],key=value)
            times.append((time.perf_counter()-start)*1000)
            counts+=best[3]
            state=step(state,best,True)
        trace.append(quality(state))
    return np.mean(trace)*100,counts,times

def main():
    groups=learn(load())
    for err in [0,.1]:
        rng=np.random.default_rng(84);blocks=[]
        for g in groups:
            pairs=list(channel(g,.1,rng))
            if g[0]['sc'] in EVAL_SCENES[3:]:
                blocks.append((g,[candidates(h if err else v,v) for h,v in pairs]))
        back=(.95,[.95,.1]) if err else (1,[1,1])
        print('error',err,'columns avg, scene means, mixed/split/unequal, search ms p50/p95')
        for name,pol,split,power,look in [
            ('switch','CP',0,0,0),('rsma','CPM',0,0,0),('split','CPM',1,0,0),
            ('switchPower','CP',0,1,0),('both','CPM',1,1,0),
            ('roll','CPM',1,1,1),('privileged','CPM',1,1,2)]:
            rows=[run(g,s,(pol,split,power,*back),look) for g,s in blocks]
            v=np.array([r[0] for r in rows])
            print(name,round(v.mean(),5),v.reshape(4,5).mean(1).round(4),np.sum([r[1] for r in rows],0),np.percentile(sum([r[2] for r in rows],[]),[50,95]).round(3),flush=True)
if __name__=='__main__':main()

