"""Offline aggregation only. Run after all five rounds."""
from pathlib import Path
import gzip
import json

import numpy as np
from scipy.stats import t
from .stage3a_deadline_eval import aggregate_budget

out = Path(__file__).parent / 'audit' / 'guard95_dev'
names = {'late':'末槽保护','early':'首槽起保护','slack':'剩余时间感知','joint95':'联合 P95'}
records = []
for rep in range(5):
    with gzip.open(out / f'round{rep}.json.gz') as f:
        raw = json.load(f)
    assert raw['ac'] and len(raw['records']) == 504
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
lines=['# 保护时机与 10 ms 关键语义交付','',
       '开发集 21 场景各取第 50 帧，6 个冻结种子，五轮交错。每轮合并车–目标需求，重复轮次不扩充统计样本。固定有限码长前置、每槽空口 1 ms、单线程性能核。按时率以首次完整接收为准，截止效用取 10 ms 内最后完成槽；五槽指标保留超时部分用于检查感知代价。','',
       '|策略|按时率均值 %|五轮范围 %|逐车全收 %|截止 100U|五槽 100J|全环 / 近场 %|P50 / P95 ms|',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for key,name in names.items():
    group=[r for r in records if r['policy']==key]
    rounds=[stats([r for r in group if r['rep']==i]) for i in range(5)]
    seeds=[stats([r for r in group if r['ep']['seed']==i]) for i in range(6)]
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
lines+=['','## 判据与场景配对','','耗时为每轮活跃槽分位数再取五轮中位数。相对极差按五轮极差除以中位数。下列差值先在各场景合并种子与重复轮次，再按场景等权计算双侧 95% t 区间。','']
for key,name in names.items():
    a=res[key]['summary']
    lines.append(f"- {name}的 P50、P95 相对极差为 {a['p50_spread']:.2f}%、{a['p95_spread']:.2f}%。")
    if key!='late':
        for k,label in [('on','按时率（百分点）'),('u','五槽 100J'),('g','全环（百分点）'),('near','近场（百分点）')]:
            lines.append(('  - 相对末槽的'+label+' {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]，胜平负 {wtl}。').format(**res[key]['paired'][k]))
        labels=['交付率','五槽效用','全环','近场','P50','P95']
        lines.append('  - 未达到计划线的项目为'+('、'.join(x for x,v in zip(labels,res[key]['gates'].values()) if not v) or '无')+'。')
lines+=['','计划和触发定义见 [plan.md](plan.md)。剩余时间感知使用此前开发集时延中位数，不使用未来槽耗时。只比较本轮同机结果，未包含感知前处理、反馈、接收端计算和排队。五轮各 126 份末槽记录分别对照既有 FF 指标与动作摘要。原始记录保存在 round0 至 round4，summary.json 另含分种子与分场景统计，计数跨轮累加。']
idx={(r['rep'],r['ep']['sc'],r['ep']['seed'],r['policy']):r for r in records}
pairs=[(x,idx[i,s,j,'early']) for (i,s,j,k),x in idx.items() if k=='joint95']
same=sum(x['actions']==y['actions'] for x,y in pairs)
equal=sum(x['flags']==y['flags'] for x,y in pairs)
delta=diff([res['joint95']['scenes'][s]['on']-res['slack']['scenes'][s]['on'] for s in ids])
res['guard']=dict(bounds=raw['bounds'],same=same,equal=equal,delta=delta)
lines+=['','## 联合 P95 核验','',f"历史连续两槽 P95（含空口）为 {raw['bounds']} ms。相对首槽起保护，{equal}/630 条轨迹的逐槽保护标记相同，{same}/630 条完整动作及波束摘要相同。",('相对原时间感知的按时率场景等权差为 {mean:+.3f} pp [{lo:+.3f}, {hi:+.3f}]。').format(**delta),'前两槽门槛超过 10 ms，后续三组门槛也分别超过 9、8、7 ms 的剩余时间上限。故所有存在未完成需求的槽必触发，与提前保护相同。计时差异不能归为新策略收益。历史样本排除第 50 帧，仍属同一批开发场景。']
x=np.loadtxt(out/'profile.csv',delimiter=',',skiprows=1)
lines+=['','## 独立剖析','','末槽保护基准，独立预热后逐槽分段，仅统计活跃槽。各阶段均值 ms（括号为均值占比），不与正式计时拼接。候选初始化分为信道后验与公共候选，候选列表创建含在公共候选。','', '|阶段|首槽|第二槽|','|---|---:|---:|']
z=[x[x[:,2]==i,3:].mean(0) for i in [0,1]]
for i,label in enumerate('语义编码 门控 信道后验 公共候选 构建观测 网络候选与功率 波束与容量 装包选择 功率细化 封装'.split()):
    lines.append('|'+label+'|'+'|'.join(f'{v[i]:.3f} ({100*v[i]/v.sum():.1f}%)' for v in z)+'|')
lines.append('|总计|'+'|'.join(f'{v.sum():.3f}' for v in z)+'|')
(out/'summary.json').write_text(json.dumps(res,default=lambda v:v.item(),allow_nan=False,indent=2),encoding='utf8')
(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
