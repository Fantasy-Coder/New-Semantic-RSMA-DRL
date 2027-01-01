from pathlib import Path
import gzip,json,hashlib
import numpy as np

out=Path(__file__).parents[1]/'audit/parallel10_dev'
source=out.parent/'two_stage_dev/seed0.json.gz'
def load(path):
    with gzip.open(path) as f:
        return json.load(f)
ref={(r['ep']['sc'],r['ep']['fr'],r['policy']):r['ep'] for r in load(source)['records']}
rounds=[load(out/f'round{i}.json.gz') for i in range(3)]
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
lines=['# 同槽双核等价对照','','开发集 105 快照，种子 0，FF。三轮整机 CPU 占用 '+str([r['cpu'] for r in rounds])+'%。每轮 1434 项需求。按时率含串行计算与每槽 1 ms 空口，不含反馈等。前两槽一列包含空口。耗时按活跃槽计算，表中为各轮分位数再取中位数。全量 12600 槽与冻结开发集轨迹的动作、波束、包、交付及感知一致。','','|策略|核|P50 / P95 ms|首槽计算 ms|前两槽 ms|逐轮 10 ms 交付率 %|均值 %|P50 / P95 极差 %|','|---|---|---|---|---|---|---|---|']
res={}
for k,label in names.items():
    v=res[k]={}
    for p in [False,True]:
        rr=[stats(r,k,p) for r in rounds]
        def col(key):return np.array([r[key] for r in rr])
        m={j:np.median(col(j)) for j in ('p50','p95','first','two')}
        a,b=[100*np.ptp(col(j))/m[j] for j in ('p50','p95')]
        v[str(p)]=dict(rounds=rr,stable=bool(a<=10 and b<=20),target=bool(min(col('rate'))>=99),median=m)
        rates=' / '.join(f'{x:.2f}' for x in col('rate'))
        lines.append(f"|{label}|{1+int(p)}|{m['p50']:.3f} / {m['p95']:.3f}|{m['first']:.3f}|{m['two']:.3f}|{rates}|{col('rate').mean():.2f}|{a:.1f} / {b:.1f}|")
    v['speed_pass']=all(v[key]['stable'] for key in ('True','False')) and all(y['p50']<x['p50'] and y['p95']<=x['p95'] for x,y in zip(v['False']['rounds'],v['True']['rounds']))
lines+=['','稳定加速判据通过情况 '+str({k:v['speed_pass'] for k,v in res.items()}),'','按快照交错串行和双核，线程常驻，核 2 和 4。初次启动在预热前修正了 Windows 线程句柄宽度。参考轨迹位于 two_stage_dev/seed0.json.gz，按 SHA-256 校验。']
(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(out/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf8')
