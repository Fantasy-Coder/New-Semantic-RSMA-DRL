from pathlib import Path
import gzip,json
from statistics import mean
out=Path(__file__).parent/'audit/two_stage_dev'
names={'late':'末槽保护','early':'持续保护 K5r','fast_common':'公共流至收齐','fast_heur':'启发式至收齐'}
rows=[]
for i in range(6):
    with gzip.open(out/f'seed{i}.json.gz') as f:
        data=json.load(f)['records']
    assert len(data)==420 and all(r['ep']['seed']==i for r in data)
    rows.extend(data)

def stats(rs):
    es=[r['ep'] for r in rs]
    done=[x['first_done_t'] if x['first_done_t'] is not None else 5 for e in es for x in e['req_events']]
    assert len(done)==1434*len(es)//105
    tx=rx=eff=priv=fast=nn=mix=both=0
    miss=[]; tail=[]
    for r in rs:
        e=r['ep']
        if any(x['first_done_t'] not in (0,1) for x in e['req_events']):
            miss.append([e['sc'],e['fr'],e['seed']])
        for t,((_,pending,quick,net),v) in enumerate(zip(r['flags'],e['slot_rx'])):
            dual=min(v[:2])>0
            received=min(v[4:])>0
            tx+=dual;rx+=received;eff+=sum(v[2:4]);priv+=v[3]
            fast+=quick;nn+=net;mix+=net and dual;both+=net and received
        cut=sum(x[2] for x in r['flags'])
        if cut:
            tail.append(e['u_by_t'][-1]-e['u_by_t'][cut-1])
    return dict(requests=len(done),cum=[100*sum(x<=t for x in done)/len(done) for t in range(5)],
                miss2=sum(x>1 for x in done),snap_miss=miss,
                **{k:mean(mean(e[k+'_by_t']) for e in es) for k in 'ugn'},
                tx=tx,rx=rx,private=100*priv/eff,fast=fast,net=nn,net_tx=mix,net_rx=both,
                tail_delta=mean(tail) if tail else None)
res={}
lines=['# 关键需求持续保护对照','','开发集 105 快照 × 6 冻结种子。FF，五槽，原版逐槽对账通过，持续保护 K5r 另对账第 50 帧。每种子 1434 个车–目标需求，重复种子不增加独立场景数。仅空口，不含计算与 ACK。','','|策略|逐槽累计交付 %|两槽后缺失|五槽 100J|全环 / 近场 %|双发 / 双收槽|私有有效 %|快通道槽|网络调用槽|调用槽双发 / 双收|','|---|---|---|---|---|---|---|---|---|---|']
for k,label in names.items():
    group=[r for r in rows if r['policy']==k]
    res[k]=[stats(group)]+[stats([r for r in group if r['ep']['seed']==i]) for i in range(6)]
    for j,v in enumerate(res[k]):
        b=res['late'][j]
        v['gates']=[v['miss2']==0,v['cum'][1]>=99,v['u']>=.99*b['u'],v['g']>=b['g']-.1,v['n']>=b['n']-.1,v['private']>=10]
        desc=label if not j else f'种子 {j-1}'
        lines.append('|'+desc+'|'+' / '.join(f'{x:.2f}' for x in v['cum'])+'|{miss2}/{requests}|{u:.4f}|{g:.3f} / {n:.3f}|{tx} / {rx}|{private:.2f}|{fast}|{net}|{net_tx} / {net_rx}|'.format(**v))
lines+=['','每组 3150 槽。网络调用表示实际构建候选，最终仍有公共流竞争和精修。调用槽双发双收仅描述使用情况。快通道切换后到末槽的效用变化见 JSON 的 tail_delta，仅对进入过快通道的快照求均值，不能推断 PPO 因果贡献。','','通过种子数依次为两槽全收、两槽至少 99%、效用、全环、近场、私有有效占比。']
for k,v in res.items():
    lines.append('- '+names[k]+' '+' / '.join(str(sum(x['gates'][j] for x in v[1:])) for j in range(6)))
    from collections import Counter
    c=Counter(r['ep']['sc'] for r in rows if r['policy']==k for x in r['ep']['req_events'] if x['first_done_t'] not in (0,1))
    assert sum(c.values())==v[0]['miss2']
    lines.append('  - 两槽后缺失按场景汇总（含种子重复） '+str(c.most_common()))
(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(out/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf8')

