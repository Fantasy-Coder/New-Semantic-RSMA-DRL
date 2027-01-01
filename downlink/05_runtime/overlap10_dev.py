"""Read-only replay of joint_speed_dev. No channel or model execution."""
import gzip, hashlib, json
from pathlib import Path

root=Path(__file__).parents[1]/'audit'
out=root/'overlap10_dev'
out.mkdir(exist_ok=True)
src=root/'two_stage_dev/seed0.json.gz'
digest=hashlib.sha256(src.read_bytes()).hexdigest()
def read(path):
    with gzip.open(path) as f: return json.load(f)
ref={(x['ep']['sc'],x['ep']['fr'],x['policy']):x['ep'] for x in read(src)['records']}
base=json.loads((root/'joint_speed_dev/summary.json').read_text())
results={}
for i in range(5):
    r=read(root/'joint_speed_dev'/f'round{i}.json.gz')
    assert r['reference']==digest and len(r['rows'])==840
    for arm in base:
        for opt in (False,True):
            seen=set()
            hits=[0,0,0]; late=[0]*5
            for sc,fr,k,v,ms in r['rows']:
                if (k,v)!=(arm,opt):continue
                assert (sc,fr) not in seen and len(ms)==5 and min(ms)>=0
                seen.add((sc,fr))
                serial=one=air=cpu=0
                times=[]
                for j,c in enumerate(ms):
                    serial+=c+1
                    # Perfect speculation, at most one slot ahead.
                    one+=c+1-(min(c,1) if j else 0)
                    # Even allow unlimited lookahead, one CPU and one radio.
                    cpu+=c
                    air=max(cpu,air)+1
                    assert air<=one+1e-9 and one<=serial+1e-9
                    times.append((serial,one,air))
                for req in ref[sc,fr,k]['req_events']:
                    t=req['first_done_t']
                    if t is None:continue
                    for j,x in enumerate(times[t]):hits[j]+=int(x<=10)
                    late[t]+=int(times[t][2]>10)
            b=base[arm][str(opt)]['rounds'][i]
            assert len(seen)==105 and hits[0]==b['ok'] and hits[2]+sum(late)+b['miss']==1434
            results.setdefault(arm+('_fast' if opt else '_base'),[]).append(dict(ok=hits,late_by_slot=late,miss=b['miss']))
(out/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf8')
lines=['# 10 ms 串行复核与重叠上界','','来源 341853f，joint_speed_dev 五轮与 two_stage_dev/seed0.json.gz。开发集 105 快照，FF，种子 0。每轮 1434 项，至少 1420 项才达到 99%。五轮重复计时，不是独立业务样本。','',
'每槽保留实测计算 c 和 1 ms 空口，首槽从零开始，ACK 额外开销取零。串行完成时间逐槽累加 c+1。假想提前一槽时从上一槽发射开始准备，后续递增 max(c,1)。无限前瞻下单核按顺序不停计算，空口完成时间为 max(累计计算, 上一槽空口完成时间)+1。两种上界均假设提前知道正确状态和 CSI，零返工，固定原轨迹和计算工作量，仅用于排除不可达目标。','',
'代码依据为 two_stage_dev.py:54–130、urllc_joint_dev6.py:78–145、stage3_step1_fixed.py:362 起、stage2_joint_eval.py:26 起。实际接收决定完成表与分片余额，进而决定保护、候选及装包。真实信道块内固定，估计逐槽更新。部分静态准备可独立，首槽编码已经计时，后续没有相同编码可藏。日志无独立阶段时长和下一槽 CSI 提前可用证据，故不计实际重叠收益。','',
'base 为原版，fast 为联合加速版。后三列为五轮按时交付条数。','','|策略|串行|提前一槽上界|无限前瞻上界|','|---|---|---|---|']
for k,rows in results.items():
    lines.append('|'+k+'|'+'|'.join(' / '.join(str(x['ok'][j]) for x in rows) for j in range(3))+'|')
lines+=['','持续保护加速版无限前瞻下仍超时的条次，按首次交付槽汇总 '+str(list(map(sum,zip(*(x['late_by_slot'] for x in results['early_fast']))))),'','复现 python -B -m downlink.overlap10_dev']
(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[-12:]))
