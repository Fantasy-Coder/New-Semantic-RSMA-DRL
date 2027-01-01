"""Read-only verification, run from repository root with python -B -m downlink.verify_layout."""
import argparse


def verify():
    from pathlib import Path
    import ast, importlib.util, re
    import downlink

    files=[f for d in downlink.__path__ for f in Path(d).glob('*.py')]
    assert len(files)==len({f.stem for f in files})
    for f in files:
        src=f.read_bytes()
        compile(src,str(f),'exec')
        if f.stem!='__init__':assert Path(importlib.util.find_spec('downlink.'+f.stem).origin).resolve()==f.resolve()
        for n in ast.walk(ast.parse(src)):
            if isinstance(n,ast.ImportFrom) and n.level==1 and n.module:
                assert importlib.util.find_spec('downlink.'+n.module), (f,n.module)
    print('modules',len(files))
    from downlink import dev6 as d, joint37 as j, main_access_eval as ma,urllc_joint_confirm37, two_stage_dev,paired_ppo,verify_data
    A=d.a.OUT
    assert A.resolve()==(Path('downlink')/'audit').resolve()
    m=d.read(A/'dev6/manifest.json')
    for f,h in m['inputs'].items():assert d.digest(d.a.ar.ROOT/f)==h
    assert {p.relative_to(A).as_posix():d.digest(p) for _,_,p in d.paths()}==m['weights']
    joint={};access={}
    for kind,i,path in d.paths():
        d.network(path)
        if kind!='pair_v2':continue
        for v in j.ARMS:
            p=path if v==j.FULL else (A/'joint_dev6' if i else j.j.OUT)/f'pair_{v}_s{i}.pt'
            joint[p.name]=d.digest(p)
            d.network(p)
            if i and v!=j.FULL:assert d.read(A/'joint_dev6'/f'{v}_{i}.json')['teacher']==d.digest(j.j.OUT/f'demo_{v}.pt')
            if v in ma.names:access[p.name]=joint[p.name]
        for v in ('N','OMA'):
            p=ma.D/f'pair_{v}_s{i}.pt'
            access[p.name]=d.digest(p)
            ma.Policy(v).load_state_dict(ma.torch.load(p,weights_only=True))
    assert joint==d.read(A/'joint_dev6/manifest.json')==d.read(A/'joint37/manifest.json')
    assert access==d.read(ma.D/'weights.json')
    print('manifests',len(m['weights']),len(joint),len(access))
    bad=[]
    for f in ['README.md','CHECKPOINT_UNIFIED37.md','CHECKPOINT_JOINT_DEV6.md','THESIS_MODEL_RESULTS_CN.md','downlink/README.md','paper/figures/README.md','paper/figures/FIGURES_GUIDE_CN.md']:
        for l in re.findall(r'\]\(([^)]+)\)',Path(f).read_text(encoding='utf-8-sig')):
            if not l.startswith(('http','#')) and not (Path(f).parent/l.split('#')[0]).exists():bad.append((f,l))
    assert not bad,bad
    print('Documentation links OK')


def replay():
    from downlink import two_stage_dev as p
    d,a=p.d,p.a
    x,y,z=d.single()
    with x,y,z:
        assert a.ar.phy.PT==a.PT and a.ar.N==a.NOISE
        old=p.load(p.OUT/'seed0.json.gz')
        ref={(x['ep']['sc'],x['ep']['fr'],x['policy']):x for x in old['records']}
        path=next(path for k,i,path in d.paths() if k=='pair_v2' and i==0)
        assert d.digest(path)==old['sha256']
        job=('K5r','pair_v2',d.network(path),0,5,1)
        model,gs=d.dev()
        for g in gs:
            a.encode(model,g)
            case=g,a.slots(g)
            for policy in p.ARMS:
                e,f,h=p.run_case(model,case,job,policy)
                del e['slot_ms']
                r=ref.pop((e['sc'],e['fr'],policy))
                assert e==r['ep'] and h==r['actions'] and list(map(list,f))==r['flags']
        assert not ref
        print('FF dev seed0',len(gs)*len(p.ARMS)*5,'slots OK')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O to enable integrity assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-dev', action='store_true')
    args = parser.parse_args()
    verify()
    if args.replay_dev:
        replay()
