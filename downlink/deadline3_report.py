"""Aggregate saved traces only. All times in ms, percentages in points."""
import gzip,json,collections
import numpy as np
from .deadline3_time import D,ev,d
def load(file):
    with gzip.open(D/file,'rt') as f:return json.load(f)
def measure(es,b,s):
    scaled=[dict(e,slot_ms=[x*s for x in e['slot_ms']]) for e in es]
    v=ev.aggregate_budget(scaled,'serial_cpu_air' if s else 'air_only',b)
    area=tx=0
    for e in scaled:
        prev=e['u_empty'];t=0
        for x,u,r in zip(e['slot_ms'],e['u_by_t'],e['slot_rx']):
            dt=x+1
            area+=max(0,min(dt,b-t))*prev
            t+=dt
            if t<=b and r[0] and r[1]:tx+=1
            prev=u
        area+=max(b-t,0)*prev
    n=v['act_slots_within']
    v.update(area=area/b/len(es),u5=float(np.mean([e['u_by_t'] for e in es])),dual_tx=tx,
             tx_pct=100*tx/n if n else None,rx_pct=100*v['dual_rx_slots']/n if n else None)
    if not n:v['peff_pct']=None
    return v
def main():
    eps={(e['i'],e['j']):e for e in load('events.json.gz')}
    groups=collections.defaultdict(list)
    for rep in range(3):
        r=load(f'round{rep}.json.gz')
        assert len(set((i,j) for i,j,x in r))==len(eps)==2205
        for i,j,x in r:
            e=dict(eps[i,j],slot_ms=x)
            for n in [0,e['n_veh']]:
                for a in ['all',str(rep)]:groups[n,e['method'],a].append(e)
    tab={};times={}
    for (n,k,a),es in groups.items():
        times[f'{n}/{k}/{a}']=np.percentile([x for e in es for x in e['slot_ms'] if x>0],[50,95]).tolist()
        for b in (5,10,20,50):
            for s in ([1,.75,.5,.25,0] if a=='all' else [1]):
                tab[f'{n}/{k}/{a}/{b}/{s}']=measure(es,b,s)
    d.save(D/'metrics.json',dict(timing=times,table=tab))
    lines=['# 开发集限时评价','', '按三轮汇总，车数 0 表示全部。U 为截止时刻，积分为窗口内时间平均。交付、全收、违约、IoU、私有占比单位均为 %。只计已按时交付需求的时延。','']
    for n in range(0,6):
        if n==1:continue
        es=groups[n,'Common','0']
        lines+= [f'## {n} 车分组（{len(es)} 快照，{len(set(e["sc"] for e in es))} 场景）','', '|预算|方案|交付|三轮范围|全收|违约|U|积分|五槽U|全环/近场|私有%|双发/双收槽|CPU P50/P95|','|---|'+'---|'*12]
        for b in (5,10,20,50):
            for k in ['Common','heur95','RSMA','BC','K2r','K5r']:
                v=tab[f'{n}/{k}/all/{b}/1']
                rates=[tab[f'{n}/{k}/{r}/{b}/1']['crit_deliv_pct'] for r in range(3)]
                t=times[f'{n}/{k}/all']
                lines.append(('|%s|%s|%.2f|%.2f–%.2f|%.2f|%.2f|%.4f|%.4f|%.4f|%.2f/%.2f|%s|%d/%d|%.2f/%.2f|')%(b,k,v['crit_deliv_pct'],min(rates),max(rates),v['per_car_all_crit_pct'],v['p_vio_pct'],v['u'],v['area'],v['u5'],v['giou'],v['niou'],'—' if v['peff_pct'] is None else round(v['peff_pct'],2),v['dual_tx'],v['dual_rx_slots'],*t))
        lines+=['','各缩放档位相对强启发式的交付差（百分点）及截止 U 差。每格依次为仅学习端缩放、双方同步缩放。0 是纯空口极限。','', '|预算|方案|100%|75%|50%|25%|0|','|---|---|---|---|---|---|---|']
        for b in (5,10,20,50):
            for k in ['K2r','K5r']:
                row=f'|{b}|{k}|'
                for s in [1,.75,.5,.25,0]:
                    v=tab[f'{n}/{k}/all/{b}/{s}']
                    for y in [1,s]:
                        h=tab[f'{n}/heur95/all/{b}/{y}']
                        row+='%+.2f/%+.3f '%(v['crit_deliv_pct']-h['crit_deliv_pct'],v['u']-h['u'])
                    row+='|'
                lines.append(row)
        lines+=['']
    (D/'report.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
