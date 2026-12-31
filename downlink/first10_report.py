"""Offline aggregation only. Run after all three rounds."""
from pathlib import Path
import gzip
import json

import numpy as np
from scipy.stats import t
from .stage3a_deadline_eval import aggregate_budget

out = Path(__file__).parent / 'audit' / 'first10_dev'
names = {'late':'末槽保护','fast_common':'首槽公共','fast_heur':'首槽启发式'}
records = []
for rep in range(3):
    with gzip.open(out / f'round{rep}.json.gz') as f:
        raw = json.load(f)
    assert raw['ac'] and len(raw['records']) == 315
    records.extend(dict(r, rep=rep) for r in raw['records'])


def stats(rs):
    es = [r['ep'] for r in rs]
    dl = aggregate_budget(es, 'serial_cpu_air', 10)
    ms = np.array([e['slot_ms'] for e in es])
    active = ms[ms > 0]
    tx = np.array([e['slot_rx'] for e in es])
    eff = tx[:,:,2:4].sum(axis=(0,1))
    finish = np.cumsum(ms+1, axis=1)
    missing = beyond = no_first = 0
    first_trigger = [0]*6
    arrivals = [0]*6
    expired_by_completed_slots = [0]*6
    for r, times in zip(rs,finish):
        ix = next((j for j,(_,pending) in enumerate(r['flags']) if pending),5)
        first_trigger[ix] += 1
        for req in r['ep']['req_events']:
            fd = req['first_done_t']
            arrivals[fd if fd is not None else 5] += 1
            if fd is None:
                missing += 1
            elif times[fd] > 10:
                beyond += 1
                expired_by_completed_slots[int(sum(times<=10))] += 1
                no_first += int(times[0]>10)
    n = dl['tot_req']
    assert missing+beyond == n-dl['delivered']
    return dict(n=n, ok=dl['delivered'], on=dl['crit_deliv_pct'], car=dl['per_car_all_crit_pct'],
                u10=dl['u'], g10=dl['giou'], near10=dl['niou'], air=100*(1-missing/n),
                u=np.mean([e['u_by_t'] for e in es]), g=np.mean([e['g_by_t'] for e in es]),
                near=np.mean([e['n_by_t'] for e in es]), late=beyond, no_first=no_first,
                missing=missing, p50=np.median(active), p95=np.percentile(active,95),
                first=np.median(ms[:,0]), dual=100*np.mean((tx[:,:,:2]>0).all(axis=2)),
                rx=100*np.mean((tx[:,:,4:]>0).all(axis=2)), private=100*eff[1]/eff.sum(),
                arrivals=arrivals, first_trigger=first_trigger,
                expired_by_completed_slots=expired_by_completed_slots,
                slots=np.mean((finish<=10).sum(axis=1)), attribution=dl['attribution'])


def diff(x):
    x=np.array(x)
    m=x.mean()
    half=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=m, lo=m-half, hi=m+half, wtl=[sum(x>1e-9), sum(abs(x)<=1e-9), sum(x<-1e-9)])


res={}
lines=['# 首槽快通道与 10 ms 关键语义交付','',
       '开发集 21 场景共 105 快照，冻结种子 0，三轮交错。每轮合并车–目标需求，重复轮次不扩充统计样本。固定有限码长前置、每槽空口 1 ms、单线程性能核。按时率以首次完整接收为准，截止效用取 10 ms 内最后完成槽；五槽指标保留超时部分用于检查感知代价。','',
       '|策略|按时率均值 %|三轮范围 %|逐车全收 %|截止 100U|五槽 100J|全环 / 近场 %|P50 / P95 ms|',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for key,name in names.items():
    group=[r for r in records if r['policy']==key]
    rounds=[stats([r for r in group if r['rep']==i]) for i in range(3)]
    seeds=[stats([r for r in group if r['ep']['seed']==i]) for i in range(1)]
    ids=sorted({r['ep']['sc'] for r in group})
    assert len(ids)==21
    scenes={s:stats([r for r in group if r['ep']['sc']==s]) for s in ids}
    avg={k:np.mean([r[k] for r in rounds]) for k in rounds[0] if np.isscalar(rounds[0][k])}
    for k in ['p50','p95']:
        v=[r[k] for r in rounds]
        avg[k]=np.median(v)
        avg[k+'_spread']=100*np.ptp(v)/avg[k]
    avg['stable']=bool(avg['p50_spread']<=10 and avg['p95_spread']<=20)
    avg['floor']=min(r['on'] for r in rounds)
    avg['peak']=max(r['on'] for r in rounds)
    res[key]=dict(summary=avg, rounds=rounds, seeds=seeds, scenes=scenes)
    base=res['late']['summary']
    if key!='late':
        res[key]['paired']={k:diff([scenes[s][k]-res['late']['scenes'][s][k] for s in ids])
                            for k in ['on','u','g','near','u10','g10','near10','car']}
        res[key]['gates']=dict(target=avg['floor']>=99, utility=avg['u']>=base['u']*.99,
                               global_iou=avg['g']>=base['g']-.1, near=avg['near']>=base['near']-.1,
                               p50=avg['p50']<=base['p50']*1.1, p95=avg['p95']<=base['p95']*1.1)
    lines.append(('|'+name+'|{on:.2f}|{floor:.2f}–{peak:.2f}|{car:.2f}|{u10:.4f}|{u:.4f}|{g:.3f} / {near:.3f}|{p50:.3f} / {p95:.3f}|').format(**avg))

lines+=['','## 逐轮对账','','各轮计数以相同一批需求为分母。超时指五槽内已交付但超过 10 ms，未交付为五槽结束仍未完成。双发和双收分母为全部时隙。','',
        '|策略|轮|成功 / 总数|按时 %|超时 / 未交付|截止全环 / 近场 %|双发 / 双收 %|有效私有 %|P50 / P95 ms|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for key,name in names.items():
    for i,r in enumerate(res[key]['rounds'],1):
        lines.append((f'|{name}|{i}|'+'{ok} / {n}|{on:.2f}|{late} / {missing}|{g10:.3f} / {near10:.3f}|{dual:.2f} / {rx:.2f}|{private:.2f}|{p50:.3f} / {p95:.3f}|').format(**r))
lines+=['','## 判据与场景配对','','耗时为每轮活跃槽分位数再取三轮中位数。相对极差按三轮极差除以中位数。下列差值先在各场景合并种子与重复轮次，再按场景等权计算双侧 95% t 区间。','']
for key,name in names.items():
    a=res[key]['summary']
    lines.append(f"- {name}的 P50、P95 相对极差为 {a['p50_spread']:.2f}%、{a['p95_spread']:.2f}%。")
    if key!='late':
        for k,label in [('on','按时率（百分点）'),('u','五槽 100J'),('g','全环（百分点）'),('near','近场（百分点）')]:
            lines.append(('  - 相对末槽的'+label+' {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]，胜平负 {wtl}。').format(**res[key]['paired'][k]))

lines+=['','首槽交付按空口首槽结束统计，末列统计 10 ms 时连首槽都没完成而最终交付的需求次数，合计三轮。','','|策略|首槽交付|五槽交付 %|首槽计算 P50 ms（三轮）|首槽未赶上次数|','|---|---:|---:|---|---:|']
for key,name in names.items():
    rr=res[key]['rounds']
    assert len({tuple(r['arrivals']) for r in rr})==1
    lines.append(f"|{name}|{rr[0]['arrivals'][0]}/{rr[0]['n']}|{rr[0]['air']:.2f}|"+' / '.join(f"{r['first']:.3f}" for r in rr)+f"|{sum(r['no_first'] for r in rr)}|")
    if key!='late':
        res[key]['pass']=all(res[key]['gates'].values()) and res[key]['summary']['stable'] and res['late']['summary']['stable']
for i in range(3):
    with gzip.open(out/f'round{i}.json.gz') as f:
        lines.append('') 
        lines.append(f"第 {i+1} 轮系统 CPU 平均占用 {json.load(f)['cpu_pct']}%。")
(out/'summary.json').write_text(json.dumps(res,default=lambda v:v.item(),allow_nan=False,indent=2),encoding='utf8')
(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
