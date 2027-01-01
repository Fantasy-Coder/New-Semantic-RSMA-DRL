from pathlib import Path
import gzip,json,hashlib
import numpy as np

out=Path(__file__).parent/'audit/joint_speed_dev'
source=out.parent/'two_stage_dev/seed0.json.gz'
def load(path):
    with gzip.open(path) as f:
        return json.load(f)
ref={(r['ep']['sc'],r['ep']['fr'],r['policy']):r['ep'] for r in load(source)['records']}
rounds=[load(out/f'round{i}.json.gz') for i in range(5)]
assert all(r['reference']==hashlib.sha256(source.read_bytes()).hexdigest() for r in rounds)
names={'late':'末槽保护','early':'持续保护 K5r','fast_common':'公共流至收齐','fast_heur':'启发式至收齐'}
def stats(r,k,par):
    vals=[]; ok=late=miss=n=0
    for sc,fr,arm,p,ms in r['rows']:
        if arm!=k or p!=par:
            continue
        vals.append(ms)
        times=np.cumsum(np.array(ms)+1)
        for req in ref[sc,fr,k]['req_events']:
            n+=1
            t=req['first_done_t']
            if t is None: miss+=1
            elif times[t]<=10: ok+=1
            else: late+=1
    assert n==1434==ok+late+miss and len(vals)==105
    x=np.array(vals)
    a,b=np.percentile(x[x>0],[50,95])
    return dict(p50=a,p95=b,first=np.median(x[:,0]),two=np.median(x[:,:2].sum(1)+2),
                ok=ok,late=late,miss=miss,rate=100*ok/n)
assert all(len(r['rows'])==840 and len({tuple(x[:4]) for x in r['rows']})==840 for r in rounds)
lines=['# 开发集联合加速核验','','21 场景，105 快照，冻结种子 0。FF，核 2，单线程。各轮 1434 项相同需求，不能视为五倍独立样本。槽内串行计算加 1 ms 空口，不含 ACK 与排队。活跃槽分位数取五轮中位数。','','|策略|版本|P50/P95 ms|首槽 ms|前两槽含空口 ms|五轮 10 ms 交付率 %|平均 %|P50/P95 极差 %|','|---|---|---|---|---|---|---|---|']
res={}
for k,label in names.items():
    v=res[k]={}
    for opt in [False,True]:
        rr=[stats(r,k,opt) for r in rounds]
        def col(j):return np.array([x[j] for x in rr])
        m={j:np.median(col(j)) for j in ('p50','p95','first','two')}
        a,b=[100*np.ptp(col(j))/m[j] for j in ('p50','p95')]
        v[str(opt)]=dict(rounds=rr,stable=bool(a<=10 and b<=20),target=bool(min(col('rate'))>=99),median=m)
        rates=' / '.join(f'{x:.2f}' for x in col('rate'))
        lines.append(f"|{label}|{['原','加速'][opt]}|{m['p50']:.3f} / {m['p95']:.3f}|{m['first']:.3f}|{m['two']:.3f}|{rates}|{col('rate').mean():.2f}|{a:.1f} / {b:.1f}|")
    ratios=[x['p50']/y['p50'] for x,y in zip(v['False']['rounds'],v['True']['rounds'])]
    v['ratios']=ratios
    v['pass']=bool(np.median(ratios)>=1.35 and v['True']['target'] and v['False']['stable'] and v['True']['stable'])
lines+=['','|策略|配对加速中位数|五槽 100J|全局 / 近场 IoU %|双发 / 双收（525 槽）|','|---|---|---|---|---|']
for k,label in names.items():
    es=[e for (_,_,arm),e in ref.items() if arm==k]
    u,g,n=[np.mean([e[j+'_by_t'] for e in es]) for j in 'ugn']
    tx,rx=[sum(min(x[i:i+2])>0 for e in es for x in e['slot_rx']) for i in [0,4]]
    lines.append(f"|{label}|{np.median(res[k]['ratios']):.3f}×|{u:.4f}|{g:.3f} / {n:.3f}|{tx} / {rx}|")
lines+=['','全量预检比较编码字段、状态、候选及功率。正式 21000 槽与 two_stage_dev/seed0.json.gz 逐槽核对动作和波束摘要、保护标志、交付和感知。五槽感知未按 10 ms 截断。','',
'持续保护验收 '+str(res['early']['pass'])+'。各轮整机负载采样中位数 % '+str([round(float(np.median([x['load'] for x in r['logs'][1:]])),1) for r in rounds]),
'','复现命令 python -B -m downlink.joint_speed_dev（需空的轮次目录，拒绝覆盖），汇总 python -B -m downlink.joint_speed_report。']
(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(out/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf8')
misses=[]
for r in rounds:
    counts=[0]*6
    for sc,fr,k,opt,ms in r['rows']:
        if k!='early' or not opt:continue
        t=np.cumsum(np.array(ms)+1)
        for e in ref[sc,fr,k]['req_events']:
            j=e['first_done_t']
            if j is None or t[j]>10: counts[5 if j is None else j]+=1
    misses.append(counts)
assert all(sum(c)==1434-x['ok'] for c,x in zip(misses,res['early']['True']['rounds']))
with (out/'report.md').open('a',encoding='utf8') as f:
    print('\n持续保护加速版逐轮超时按原轨迹首次交付槽 1 至 5、五槽未交付分类，单位为需求条次，重复回放不独立。',misses,file=f)
