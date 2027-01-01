"""DEV frame 50. Extract local geometry with the original association, without modifying source."""
import inspect,pickle
from . import joint_screen as j,dev6 as d
from .evaluate import codec
from pathlib import Path
out=Path(__file__).parents[1]/'audit/chain_dev'
def local():
    _,gs=d.dev()
    ids={g[0]['sc'] for g in gs}
    src=inspect.getsource(j.load).replace('in FRAME_LIST','in [50]').replace('objs[oid]=dict(', 'objs[oid]=dict(local=l,').replace('data.append(dict(sc=', 'data.append(dict(T=T,rsu=rs[0][:2,3],sc=')
    ns=vars(j).copy()
    exec(src,ns)
    data=ns['load']([('train',i) for i in sorted(ids)],codec)
    assert {(s['sc'],s['fr']) for s in data}=={(i,50) for i in ids}
    return data
if __name__=='__main__':
    with (out/'local.tmp').open('xb') as f:pickle.dump(local(),f)
