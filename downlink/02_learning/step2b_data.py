"""Step 2B development-only split and offline teacher demonstrations."""
import collections,json,pickle
import numpy as np
from threadpoolctl import threadpool_limits
from unittest.mock import patch
from . import step2a as a
from .audit_motion import motion
from .joint_screen import load
from .evaluate import codec

TRAIN=(15,26,39,49,59,72,86)
ROOT=a.ar.ROOT
def draws(g,index):
    # Only training changes the random draw ID, preserving the original law.
    return a.ref.make_block_fading_slots(g,g[0]['sc'],g[0]['fr']+index*1000,True,4.,.02)[2]
def prepare():
    model,ev=a.data()
    assert set(TRAIN).isdisjoint(g[0]['sc'] for g in ev)
    groups=collections.defaultdict(list)
    for s in load([('train',i) for i in TRAIN],codec):groups[s['sc'],s['fr']].append(s)
    gs=list(groups.values());assert len(gs)==35
    meta=motion(gs)
    for g in gs:
        for s in g:
            for k,o in s['o'].items():
                o['motion']=meta[f"{s['sc']}/{s['fr']}/{s['car']}/{k}"]
                if o['motion'][1] is None:o['motion'][1]=[0.,0.]
        a.encode(model,g)
    with (ROOT/'tmp_2b_groups').open('wb') as f:pickle.dump(gs,f)
    print('training scenes',TRAIN,flush=True)
    samples=[]
    for draw in range(6):
        for i,g in enumerate(gs):
            state=a.empty(g); ledger={}
            for t,(H,G,post) in enumerate(draws(g,draw)):
                cand,W=a.fast(g,H,post,t,'CPM',legacy8=True)
                act=a.select(g,state,'CPM',cand)
                if not act:continue
                beam=W[act[2]]
                samples.append((i,state,H,t,((abs(beam)**2).sum(0)/a.PT)))
                state,ledger,_=a.apply(state,ledger,act,'CPM',beam,G,t)
        print('teacher',draw,len(samples),flush=True)
    with (ROOT/'tmp_2b_teacher').open('wb') as f:pickle.dump(samples,f)
if __name__=='__main__':
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT):prepare()
