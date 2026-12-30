"""One-seed matched control. Mask all private logits from likelihood and execution."""
import json
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from unittest.mock import patch
from . import hppo_gae as h,hppo_eval as ev
from .hppo_gae import a,decide,mask
OUT=a.OUT/'equal_private'

def reduced(j):
    m=mask(j);m[:,1:]=0
    return m

def equal_decide(g,state,H,post,t,j,z):
    z=z.copy();z[1:]=0
    return decide(g,state,H,post,t,j,z)

def check():
    agent=h.Policy()
    agent.load_state_dict(torch.load(OUT/'hppo0.pt',weights_only=True))
    agent.eval()
    model,gs=a.data()
    assert not set(h.TRAIN)&{g[0]['sc'] for g in gs}
    rows=[]
    for g,r in zip(gs,a.reference_rows(),strict=True):
        rows.extend(ev.evaluate(g,a.slots(g),'equal0',model,agent,r))
    assert len(rows)==525
    (OUT/'deploy0.json').write_text(json.dumps(rows,default=lambda v:v.item()))
    print('utility, iou, near', [100*np.mean([r[k] for r in rows if r[k]!=None]) for k in ['driving','iou','near']])
    print('C P M idle, fallback, both', [sum(r['mode']==m for r in rows) for m in ['C','P','M','idle']],sum(r['fallback'] for r in rows),sum(r['stats'].get('sent_c',0)>0 and r['stats'].get('sent_p',0)>0 for r in rows))

if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(h,OUT=OUT,mask=reduced,decide=equal_decide),patch.multiple(ev,observe=h.observe,decide=equal_decide):
        h.train([0])
        check()
