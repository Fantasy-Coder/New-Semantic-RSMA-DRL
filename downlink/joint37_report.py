"""Summarize joint37 original per-slot timings and paired development results."""
import gzip,json
from pathlib import Path
import numpy as np
from scipy.stats import t,binomtest

D=Path(__file__).parent/'audit'/'joint37'
arms=['full_nofb','switch','sdma','full_lvl4']
def paired(d):
    d=np.asarray(d)
    n=len(d)
    h=t.ppf(.975,n-1)*np.std(d,ddof=1)/np.sqrt(n)
    w=int(sum(d>1e-10))
    l=int(sum(d< -1e-10))
    return dict(mean=d.mean(),lo=d.mean()-h,hi=d.mean()+h,wtl=[w,n-w-l,l],
                sign_p=binomtest(w,w+l).pvalue if w+l else 1.)

def summarize():
    rows={v:[] for v in arms}
    times={v:[] for v in arms}
    for rnd in range(3):
        for s in range(6):
            with gzip.open(D/f'round{rnd}_seed{s}.json.gz','rt') as file:
                batch=json.load(file)
            for v in arms:
                for item in batch[v]:
                    m=item['metrics']
                    if not rnd: rows[v].append(dict(m,seed=s))
                    times[v].extend((rnd,s,m['cars'],r['ms'],r['t']) for r in item['slots'] if r['active'])
    keys=['u100','glob_iou','near_iou']
    def stats(rs,tm):
        out={k:float(np.mean([m[k] for m in rs])) for k in keys}
        for k in ['req_ok','req_tot','dual_tx','dual_rx','eff_p','eff_c','ref_trig','ref_chg']:
            out[k]=sum(m[k] for m in rs)
        out['delivery']=100*out['req_ok']/out['req_tot']
        out['private']=100*out['eff_p']/(out['eff_c']+out['eff_p'])
        out['latency']=np.percentile([x[3] for x in tm],[50,95]).tolist()
        return out
    total={}
    for v in arms:
        assert len(rows[v])==1110
        tm=times[v]
        total[v]=dict(overall=stats(rows[v],tm),
          by_seed=[stats([m for m in rows[v] if m['seed']==s],[x for x in tm if x[1]==s]) for s in range(6)],
          round_ms=[np.percentile([x[3] for x in tm if x[0]==r],[50,95]).tolist() for r in range(3)],
          cars_ms={n:np.percentile([x[3] for x in tm if x[2]==n],[50,95]).tolist() for n in sorted(set(x[2] for x in tm))})
    scenes=sorted({m['scene'] for m in rows[arms[0]]})
    assert len(scenes)==37
    contrasts={}
    for v in arms[1:]:
        lhs,rhs=rows[arms[0]],rows[v]
        assert all(all(a[k]==b[k] for k in ('seed','scene','frame','req_tot')) for a,b in zip(lhs,rhs,strict=True))
        effects={}
        for sc in scenes:
            group=[(a,b) for a,b in zip(lhs,rhs) if a['scene']==sc]
            assert len(group)==30
            effects[sc]={k:np.mean([a[k]-b[k] for a,b in group]) for k in keys}
            effects[sc]['delivery']=100*sum(a['req_ok']-b['req_ok'] for a,b in group)/sum(a['req_tot'] for a,b in group)
        contrasts[v]=dict(scenes=effects,paired={k:paired([e[k] for e in effects.values()]) for k in keys+['delivery']})
    out=dict(arms=total,contrasts=contrasts)
    with (D/'summary.json').open('x',encoding='utf8') as file: json.dump(out,file,indent=2)
    lines=['# 六种子联合消融 · 已查看的算法留出集（补充验证）','',
      '37 场景，每场景 5 帧，每帧 5 槽。固定 orig 与 K=5 上限。效用为五槽平均乘 100。交付按需求汇总，双发和双收按全部 5550 槽统计。计时仅用活跃槽，三轮交错合并，含首槽编码和封装，未计空口和实际解码。','',
      '|方案|U|全局 %|近场 %|关键交付 %|双发/双收|有效私有 %|P50/P95 ms|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in arms:
        o=total[v]['overall']
        lines.append('|{}|{u100:.5f}|{glob_iou:.4f}|{near_iou:.4f}|{delivery:.3f}|{dual_tx}/{dual_rx}|{private:.2f}|{latency[0]:.3f}/{latency[1]:.3f}|'.format(v,**o))
    lines+=['','## 完整方案减 Switch','','|种子|完整 U|Switch U|ΔU|全局 Δpp|近场 Δpp|P50 Δms|P95 Δms|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for s,(a,b) in enumerate(zip(total[arms[0]]['by_seed'],total['switch']['by_seed'])):
        values=[a['u100'],b['u100']]+[a[k]-b[k] for k in keys]+[x-y for x,y in zip(a['latency'],b['latency'])]
        lines.append('|'+str(s)+'|'+'|'.join(f'{x:.5f}' for x in values)+'|')
    lines+=['','## 场景等权配对结果','','先在每个场景内聚合六种子，不把种子当独立场景。主检验为完整减 Switch 的 U，其余为描述性比较。','']
    for v in arms[1:]:
        for k,r in contrasts[v]['paired'].items():
            lines.append(('- 完整减 {}，{} {mean:+.5f}，95% CI [{lo:+.5f}, {hi:+.5f}]，胜平负 {wtl}，双侧符号检验 p={sign_p:.5f}').format(v,k,**r))
    (D/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))

if __name__=='__main__': summarize()
