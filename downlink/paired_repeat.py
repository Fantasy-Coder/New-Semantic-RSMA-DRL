"""Frozen development-channel replication; no new scenes, no policy selection."""
import json
from unittest.mock import patch
import numpy as np
import torch
from scipy.stats import t
from threadpoolctl import threadpool_limits
from . import paired_ppo as p
from .hppo_gae import a,Policy,TRAIN,draws,observe
from . import hppo_eval as ev

def exclude_m(module,args,out):
    out=out.clone();out[:,2]=-torch.inf
    return out

def run():
    model,gs=a.data()
    assert len(gs)==105 and not set(TRAIN)&{g[0]['sc'] for g in gs}
    agents={}
    for seed in range(3):
        for k in ('bc','pair','noM'):
            agent=Policy()
            file=p.b.OUT/f'bc{seed}.pt' if k=='bc' else p.OUT/f'pair{seed}.pt'
            agent.load_state_dict(torch.load(file,weights_only=True))
            if k=='noM':agent.mode.register_forward_hook(exclude_m)
            agents[k+str(seed)]=agent.eval()
    rows=[];rng=np.random.default_rng(88)
    for draw in (201,202,203):
        for i in rng.permutation(len(gs)):
            g=gs[i];slots=list(draws(g,draw))
            for tag in rng.permutation(list(agents)):
                z=ev.evaluate(g,slots,tag,model,agents[tag],g[0])
                rows.append([draw,g[0]['sc'],g[0]['fr'],tag,*[100*np.mean([r[k] for r in z if r[k]!=None]) for k in ('driving','iou','near')],sum(r['mode']=='M' for r in z),sum(r['stats'].get('eff_p',0) for r in z),sum(r['stats'].get('eff_c',0) for r in z)])
        print('draw',draw,flush=True)
    (p.OUT/'repeat.json').write_text(json.dumps(rows,default=lambda v:v.item()))
    def scores(k):
        return np.array([[[[r[4:7] for r in rows if r[3]==k+str(i) and r[0]==d and r[1]==s] for s in sorted({r[1] for r in rows})] for d in (201,202,203)] for i in range(3)]).mean(3)
    res={}
    for k in ('pair','bc','noM'):
        z=scores(k)
        assert z.shape==(3,3,21,3)
        print(k,z.mean((0,1,2)),flush=True)
        res[k]=z.mean((0,1,2)).tolist()
        if k=='pair':continue
        raw=scores('pair')-z
        d=raw.mean((0,1));m=d.mean(0);half=t.ppf(.975,20)*d.std(0,ddof=1)/np.sqrt(21)
        res['vs_'+k]=dict(mean=m.tolist(),lo=(m-half).tolist(),hi=(m+half).tolist(),by_draw=raw.mean((0,2))[:,0].tolist(),by_seed=raw.mean((1,2))[:,0].tolist())
        print(res['vs_'+k])
    (p.OUT/'replication.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    torch.set_num_threads(1);a.cv2.setNumThreads(1)
    with threadpool_limits(1),patch.object(a.ar,'N',a.NOISE),patch.object(a.ar.phy,'PT',a.PT),patch.multiple(ev,observe=observe,LEGACY=False):run()
