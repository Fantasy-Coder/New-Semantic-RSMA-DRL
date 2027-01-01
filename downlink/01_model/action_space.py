"""Core candidate generation, packet action enumeration, and state transition."""
import numpy as np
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
