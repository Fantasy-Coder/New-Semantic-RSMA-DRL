import gzip,json,csv
from pathlib import Path
import numpy as np
from .deadline3_report import measure
p=Path(__file__).parents[1]/'audit'/'timing5_dev'
def read(f):
    with gzip.open(f) as fp:return json.load(fp)
ref={(e['sc'],e['fr'],e['method'],e['seed']):e for e,_ in read(p.parent/'urllc_joint_dev6'/'raw.json.gz')['episodes'] if e['arm']=='FF'}
rounds=[read(p/f'round{i}.json.gz') for i in range(5)]
lines=['# 开发集有限码长前置调度五轮计时','', '105 快照，学习方案六种子，常规基线各运行一次每快照。末槽保护开启。单线程 CPU 固定逻辑核 2，30 秒预热，每轮随机快照顺序并在快照内随机交错。计时包含首槽编码至线序封装，截止统计每槽另加 1 ms。','']
res={}
for m in ['Common','heur95','K5r']:
    rows=[]
    for r in rounds:
        es=[dict(ref[tuple(key)],slot_ms=ms) for key,ms,_ in r['records'] if key[2]==m]
        x=[t for e in es for t in e['slot_ms'] if t>0]
        rows.append([*np.percentile(x,[50,95]),np.median([e['slot_ms'][0] for e in es]),*[measure(es,b,1)['crit_deliv_pct'] for b in [5,10,20,50]]])
    z=np.array(rows)
    gaps=np.ptp(z,axis=0)[:2]/np.median(z,axis=0)[:2]*100
    trend=(np.diff(z[:,:2],axis=0)>0).all(axis=0)
    passed=bool((gaps<=[10,20]).all() and not trend.any())
    res[m]=dict(rows=rows,gaps=gaps.tolist(),trend=trend.tolist(),passed=passed)
    lines += ['## '+m,'','|轮|P50 ms|P95 ms|首槽中位 ms|5 ms %|10 ms %|20 ms %|50 ms %|','|---|---|---|---|---|---|---|---|']
    lines += ['|'+str(i+1)+'|'+'|'.join(f'{x:.3f}' for x in row)+'|' for i,row in enumerate(rows)]
    lines += ['',f'P50、P95 相对极差分别为 {gaps[0]:.2f}%、{gaps[1]:.2f}%。稳定性判定为'+('通过' if passed else '未通过')+'。','']
core=list(csv.DictReader(open(p/'core.csv',encoding='utf-8-sig'))) if (p/'core.csv').exists() else []
lines+=['## 系统诊断','','|轮|墙钟 s|线程时间占比 %|线程周期数/十亿|系统平均负载 %|末尾 RSS MiB|GC 各代次数|核心性能 % / 样本数|','|---|---|---|---|---|---|---|---|']
for i,r in enumerate(rounds):
    h=r['monitor']
    a,b=h[0],h[-1]
    dt=b['t']-a['t']
    perf=[float(c['perf']) for c in core if a['t']<=float(c['t'])<=b['t']]
    assert all(x['core']==2 and x['ac'] for x in h)
    lines.append(f"|{i+1}|{dt:.2f}|{100*(b['thread']-a['thread'])/dt:.2f}|{(b['cycles']-a['cycles'])/1e9:.2f}|{np.mean([x['load'] for x in h[1:]]):.1f}|{b['rss']/2**20:.2f}|{np.subtract(b['gc'],a['gc']).tolist()}|"+(f'{np.mean(perf):.1f} / {len(perf)}' if perf else '缺测')+'|')
lines+=['','线程时间和周期覆盖整轮回放，包括仿真与核验。系统负载为采样均值。核心性能取外部 CIM 同期采样，缺失不填补。每轮 840 条轨迹与原开发集非计时字段对账，动作与波束摘要跨轮一致。']
(p/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(p/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf8')
