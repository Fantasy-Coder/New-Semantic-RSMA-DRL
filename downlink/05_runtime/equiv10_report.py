from pathlib import Path
import json,gzip,numpy as np
out=Path(__file__).parents[1]/'audit/equiv10_dev'
logs=[]
lines=['# 首槽起保护的等价加速核验','', '开发集第50帧，21场景、6种子，FF，逻辑核2，30秒预热，同场景种子内随机交错，编译在计时外。首轮基准与既有动作波束摘要核验，后续各轮逐条对账。每轮1740项需求，串行计算加空口。','', '|轮|实现|活跃P50|P95|首槽P50|前两槽计算和P50|10 ms成功|按时率 %|截止100U|','|---|---|---|---|---|---|---|---|---|']
for i in range(5):
    records=json.load(gzip.open(out/f'round{i}.json.gz'))
    ref={}
    for r in records:
        e=r['ep'].copy()
        e.pop('slot_ms')
        key=e['sc'],e['seed']
        assert ref.setdefault(key,(e,r['actions']))==(e,r['actions'])
    assert len(ref)==126
    for k,name in enumerate(['原版','加速']):
        es=[r['ep'] for r in records if r['opt']==k]
        x=np.array([e['slot_ms'] for e in es])
        last=(np.cumsum(1+x,axis=1)<=10).sum(1)
        ok=sum(v['first_done_t'] is not None and v['first_done_t']<t for e,t in zip(es,last) for v in e['req_events'])
        assert sum(len(e['req_events']) for e in es)==1740
        u=np.mean([[e['u_empty'],*e['u_by_t']][t] for e,t in zip(es,last)])
        vals=[*np.percentile(x[x>0],[50,95]),np.median(x[:,0]),np.median(x[:,:2].sum(1)),ok,ok/17.4,u]
        logs.append(vals)
        lines.append(f'|{i+1}|{name}|'+ '|'.join(f'{v:.3f}' for v in vals)+'|')
for k in [0,1]:
    v=np.array(logs[k::2]);med=np.median(v,axis=0)
    lines.append(f'\n实现 {k} 平均按时率 {v[:,5].mean():.3f}%，最低 {v[:,5].min():.3f}%，P50/P95 相对极差 {100*np.ptp(v[:,:2],axis=0)/med[:2]}%。')
    if not k:base=med
lines.append(f'\n活跃 P50、P95、首槽、前两槽计算和的中位数加速比分别为 {base[:4]/med[:4]}。')
lines.append('本批五槽效用、全环、近场分别为 '+str([float(np.mean([e[z] for e in es])) for z in ['u_by_t','g_by_t','n_by_t']])+'。提前保护自身的全环损失仍存在。')
(out/'report.md').write_text('\n'.join(lines),encoding='utf8')
print('\n'.join(lines))
