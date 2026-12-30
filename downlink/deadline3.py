from . import stage25_equiv_audit as eq, dev6 as d
import numpy as np
D=d.a.OUT/'deadline3'

def setup():
    m,gs=d.dev()
    jobs=[('Common','Common',None,-1,1,0),('heur95','heur95',None,-1,5,1),('RSMA','RSMA',None,-1,1,0)]
    hashes=d.read(d.D/'manifest.json')['weights']
    for kind,i,path in d.paths():
        assert d.digest(path)==hashes[path.relative_to(d.a.OUT).as_posix()]
        net=d.network(path)
        for k in ([5] if kind=='bc' else [2,5]):
            jobs.append(('BC' if kind=='bc' else f'K{k}r',kind,net,i,k,1))
    assert len(jobs)==21 and len(gs)==105
    return m,gs,jobs

def audit():
    m,gs,jobs=setup()
    for arm in ['orig','lexico_s5']:
        if arm=='lexico_s5':
            for g in gs:d.a.encode(m,g)
        out=D/(arm+'.json')
        r=d.read(out) if out.exists() else eq.audit_arm(gs,m,jobs,arm)
        if not out.exists():d.save(out,r)
        print(r,flush=True)
        assert not any(r[k] for k in ('cap_missing','tol_violations','disc_mismatches'))

if __name__=='__main__':
    l,n,p=d.single()
    with l,n,p:audit()

