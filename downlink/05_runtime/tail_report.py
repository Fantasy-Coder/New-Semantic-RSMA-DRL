from pathlib import Path
import json,gzip
from collections import Counter,defaultdict
import numpy as np
out=Path(__file__).parents[1]/'audit/tail_ff'
def load(path):
    with gzip.open(path) as f:return json.load(f)
ref={(x['ep']['sc'],x['ep']['fr']):x['ep'] for x in load(out.parent/'two_stage_dev/seed0.json.gz')['records'] if x['policy']=='early'}
lines=['# 持续保护的时延与无线交付诊断','','105 开发快照，种子 0，每轮同一批 1434 项需求。每轮顺序随机，单核 2，FF。墙钟含插桩，首次完整收到时止，逐槽加 1 ms 空口。排队、反馈及接收处理未计。','','|轮|活跃槽 P50 / P95 / P99 / 最大 ms|10 ms 按时率|第 1 / 2 / 3 槽交付但超时|需求完成 P99 ms|线程 / 墙钟合计 ms|整机占用 %|','|---|---|---|---|---|---|---|']
rows=[]; modules=defaultdict(list); stats=[]
for r in range(5):
    run=load(out/f'round{r}.json.gz')
    late=Counter();times=[];wall=[];cpu=[]
    for key,ms,marks,events in run['data']:
        arr=np.cumsum(np.array(ms)+1)
        for req in ref[tuple(key)]['req_events']:
            j=req['first_done_t']
            times.append(arr[j])
            if arr[j]>10:late[j]+=1
        i=0
        for t,m in enumerate(ms):
            assert marks[i][0]=='start'
            k=i
            while marks[k][0]!='wire':k+=1
            q=marks[i:k+1];i=k+1
            if not m:continue
            parts={b[0]:(b[1]-a[1])/1e6 for a,b in zip(q,q[1:])}
            for name,val in parts.items():modules[name].append(val)
            w=(q[-1][1]-q[0][1])/1e6
            ct=(q[-1][2]-q[0][2])/1e6
            wall.append(w);cpu.append(ct)
            rows.append(dict(key=key+[t],rep=r,ms=m,thread=ct,cycles=q[-1][3]-q[0][3],gc=any(q[0][1]<=x[1]<=q[-1][1] for x in events),parts=parts))
    assert len(times)==1434
    v=[x['ms'] for x in rows if x['rep']==r]
    perc=np.percentile(v,[50,95,99,100])
    rate=100*(1-sum(late.values())/1434)
    stats.append(dict(rate=rate,perc=perc.tolist(),late=dict(late)))
    lines.append(f"|{r+1}|"+' / '.join(f'{x:.3f}' for x in perc)+f"|{rate:.2f}%|{late[0]} / {late[1]} / {late[2]}|{sorted(times)[1419]:.3f}|{sum(cpu):.1f} / {sum(wall):.1f}|{np.mean([x['load'] for x in run['logs'][1:]]):.1f}|")
lines+=['','## 长尾定位','','|模块|均值 ms|P99 ms|累计占比 %|','|---|---|---|---|']
total=sum(map(sum,modules.values()))
for k,v in modules.items():lines.append(f'|{k}|{np.mean(v):.3f}|{np.percentile(v,99):.3f}|{100*sum(v)/total:.1f}|')
by=defaultdict(list)
for x in rows:by[tuple(x['key'])].append(x)
assert all(len(g)==5 for g in by.values())
rare=[]
for x in sorted(rows,key=lambda x:-x['ms']):
    g=by[tuple(x['key'])]
    x['wr']=x['ms']/np.median([a['ms'] for a in g])
    x['cr']=x['cycles']/np.median([a['cycles'] for a in g])
    if x['ms']>10:rare.append(x)
lines+=['',f"活跃槽 {len(rows)}，超过 10 ms 共 {len(rare)}，其中墙钟翻倍且周期不超过同槽中位数 1.25 倍的有 {sum(x['wr']>=2 and x['cr']<=1.25 for x in rare)}，与 GC 事件重叠 {sum(x['gc'] for x in rare)}。线程时钟读数为零 {sum(x['thread']==0 for x in rows)} 次，仅解释汇总。",'', '历史异常位置 sc16/fr30/槽2 本次五轮 ms '+str([round(x['ms'],3) for x in by[16,30,1]]),'','最慢五槽按场景、帧、零起算槽、耗时、最慢模块、墙钟倍数、周期倍数、GC 列出。']
for x in sorted(rows,key=lambda x:-x['ms'])[:5]:
    lines.append(f"- {x['key']} {x['ms']:.3f} ms {max(x['parts'],key=x['parts'].get)} {x['wr']:.2f} / {x['cr']:.2f} {x['gc']}")
(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(out/'stats.json').write_text(json.dumps(dict(stats=stats,rare=rare),indent=2))

radio=json.loads((out/'radio.json').read_text())
lines+=['','## 保持动作的离线估算','','每轮允许最多 14 项超时。按每项首次完成槽累计计算，分别求全部计算均匀加速、仅候选路径均匀加速所需的最小倍率。固定空口、状态与动作，未模拟部署开销。network 包括观测、网络和功率映射。','','|轮|全路径加速倍数|仅候选路径倍数|','|---|---|---|']
for i in range(5):
    factors=[];nn=[]
    for k,e in ref.items():
        for req in e['req_events']:
            n=req['first_done_t']+1
            z=[by[(*k,t)][i] for t in range(n) if (*k,t) in by]
            w=sum(x['ms'] for x in z)
            h=sum(x['parts']['network'] for x in z)
            factors.append(w/(10-n))
            nn.append(h/(10-n-w+h) if 10-n-w+h>0 else float('inf'))
    lines.append(f'|{i+1}|{sorted(factors)[1419]:.3f}|{sorted(nn)[1419]:.3f}|')
lines+=['','## 五槽空口归因','','|数据与策略|需求|两槽完成|五槽完成|有解码失败 / 仅残片 / 未排|','|---|---|---|---|---|']
for k in ['late','early']:
    for typ,v in list(radio[k].items())[:2]:
        lines.append(f"|{k} {typ}|{v['n']}|{v['two']}|{v['done']}|{v.get('decode',0)} / {v.get('partial',0)} / {v.get('unscheduled',0)}|")
for k in ['37_SS','37_SF','37_FF']:
    v=radio[k]
    lines.append(f"|{k}|{v['n']}|{v['two']}|{v['done']}|{v['decode']} / {v['partial']} / {v['unscheduled']}|")
lines+=['','开发集原估计与理想 CSI 只改变可用信道信息，理想条件用 G 作观测、后验方差为零。净差包含动作选择与预测容量变化。37 场景只读旧末槽保护归档，SS 香农规划及解码，SF 香农规划加短包复核，FF 短包前置及复核。归因按五槽失败需求中曾出现解码失败优先，再看残片和未排，不能解释为排他因果。','', '结论：五轮均未过 99%。历史异常未复现，无法追溯单次原因。周期与墙钟偏离仅提示等待或频率波动，线程时钟粒度不足以作单槽归因。即使没有极端暂停，第二槽截止仍是主要瓶颈。复现顺序为 downlink.tail_ff、downlink.tail_radio、downlink.tail_report，前两项需新输出目录。']
(out/'report.md').write_bytes(('\n'.join(lines)+'\n').encode('utf8'))
