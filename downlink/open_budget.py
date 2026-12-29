"""Matched downlink screen. python -B -m downlink.open_budget"""
from collections import defaultdict
import numpy as np
from downlink.joint_screen import load, learn, candidates, channel, score, EVAL_SCENES

HEADER = 48  # per fragment, bits

def options(group, done, parts, levels):
    public = defaultdict(list)
    private = [[] for _ in group]
    for i,s in enumerate(group):
        for k,o in s['o'].items():
            old = done[i].get(k,0)
            for j in levels:
                if j <= old:
                    continue
                gain = float(o['ET'][j]-o['ET'][old])
                if gain <= 0:
                    continue
                # Box and hull are independent records, no fictitious delta coding.
                left = o['c'][j]-parts[i].get((k,j),0)
                key = k,j,left
                public[key].append((i,gain))
                private[i].append((key,[(i,gain)]))
    def rank(p):
        return -sum(g for _,g in p[1])/(p[0][2]+HEADER)
    return [sorted(public.items(),key=rank)]+[sorted(p,key=rank) for p in private]

def plan(orders, ids, rates, mode, bc, bp):
    used=set()
    packets=[]
    utility=0.
    for i in [-1]+ids:
        cap = rates[:,0].min()*bc if i<0 else rates[i,1]*bp[int(len(ids)>1)]
        if mode=='P' and i<0:
            cap=0
        room=start=int(cap)//8*8
        items=[]
        # Complete records first, at most one last partial per stream.
        for partial in (False,True):
            for (k,j,left),users in orders[i+1]:
                if room<=HEADER:
                    break
                if left+HEADER>room and not partial:
                    continue
                eligible=[(u,g) for u,g in users if (u,k) not in used]
                if not eligible:
                    continue
                take=min(left,room-HEADER)
                room-=take+HEADER
                for u,g in eligible:
                    items.append((u,k,j,take,left))
                    used.add((u,k))
                    utility+=g*take/left
        if not items and (i>=0 or mode!='P'):
            return None
        packets.append((start-room,items))
    return utility,packets

def run(group,seq,pol,bc,bp,levels=(1,2)):
    done=[{} for s in group]
    parts=[{} for s in group]
    trace=[]; modes=[]
    for slot in seq:
        orders=options(group,done,parts,levels)
        best=0.; action=None
        for mode,ids,e,a in slot:
            if mode not in pol or any(not orders[i+1] for i in ids):
                continue
            choice=plan(orders,ids,e,mode,bc,bp)
            if choice and choice[0]>best:
                best=choice[0]
                action=mode,choice[1],a
        if action:
            mode,packets,a=action
            modes.append(mode)
            for idx,(size,items) in enumerate(packets):
                for u,k,j,take,left in items:
                    if packets[0][0]>a[u,0] or (idx and size>a[u,1]):
                        continue
                    if take==left:
                        done[u][k]=j
                    else:
                        parts[u][k,j]=parts[u].get((k,j),0)+take
        trace.append(np.mean([score(s,ch) for s,ch in zip(group,done)]))
    return np.array(trace),modes

def main():
    groups=learn(load())
    for err in (0,.1):
        rng=np.random.default_rng(84)
        blocks=[(g,[candidates(h if err else v,v) for h,v in channel(g,.1,rng)]) for g in groups]
        train=[b for b in blocks if b[0][0]['sc'] in EVAL_SCENES[:3]]
        test=[b for b in blocks if b[0][0]['sc'] in EVAL_SCENES[3:]]
        grid=[1.] if not err else [.05,.1,.15,.2,.25,.5,.75,.95,1.]
        bc=max(grid,key=lambda f:np.mean([run(*b,'C',f,(1,1))[0] for b in train]))
        def filtered(multi):
            return [(g,[[c for c in slot if c[0]=='P' and (len(c[1])>1)==multi] for slot in seq]) for g,seq in train]
        bp=[]
        for multi in [False,True]:
            subset=filtered(multi)
            bp.append(max(grid,key=lambda f:np.mean([run(*b,'P',1,(f,f))[0] for b in subset])))
        print('error,backoff',err,bc,bp)
        scores={}
        for pol,levels in [('C',(1,2)),('P',(1,2)),('CP',(1,2)),('CPM',(1,2)),('CPM',(1,)),('CPM',(2,))]:
            results=[run(*b,pol,bc,bp,levels) for b in test]
            tr=np.array([r[0] for r in results])*100
            modes=sum([r[1] for r in results],[])
            print(pol,levels,tr.mean(0).round(3),'avg',round(tr.mean(),3),'C/P/M',[modes.count(m) for m in 'CPM'])
            if len(levels)==2:
                scores[pol]=tr
        delta=scores['CPM']-scores['CP']
        print('paired RSMA-Switch pp per scene',np.round([np.mean([d for d,b in zip(delta,test) if b[0][0]['sc']==sc]) for sc in EVAL_SCENES[3:]],4))
if __name__=='__main__':
    main()

