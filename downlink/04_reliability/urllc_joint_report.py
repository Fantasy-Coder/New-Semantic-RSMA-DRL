"""Rebuild tables from saved traces without replaying the simulation."""
import gzip
import json
import numpy as np
from .urllc_joint_dev import OUT, measure, ARMS


def main():
    with gzip.open(OUT/'raw.json.gz','rt',encoding='utf8') as fp:
        raw=json.load(fp)
    lines=['# 短包、关键交付与截止违约联合探针','',
           '21 开发场景各一帧，K5r 仅冻结种子 0。SS 为香农，SF 仅收端检查短包，FF 同时前置短包规划。全部使用末槽保护。每组需求相同，三轮只重复计时。','',
           '|策略|口径|空口五槽成功/总数|违约 %|全收 %|五槽 100J|公/私通过 %|双发/双收槽|活跃 P50/P95 ms|',
           '|---|---|---|---|---|---|---|---|---|']
    detail=['|策略|口径|预算 ms|按时 %（三轮范围）|违约 %|截止效用|成功均时 ms|',
            '|---|---|---|---|---|---|---|']
    result={}
    for method in ['Common','heur95','K5r']:
        for arm in ARMS:
            es=[(e,ms) for e,ms in raw['episodes'] if e['method']==method and e['arm']==arm]
            assert len(es)==21
            runs=[[dict(e,slot_ms=ms[r]) for e,ms in es] for r in range(3)]
            v=measure(runs[0],5,0)
            # Scaling CPU to zero also clears the legacy active flag. Restore from original rows.
            slots=[r for e in runs[0] for r in e["slot_rx"]]
            n=sum(t>0 for e in runs[0] for t in e["slot_ms"])
            rx=sum(r[4]>0 and r[5]>0 for r in slots)
            assert rx<=v["dual_tx"]<=n
            v.update(act_slots_within=n,dual_rx_slots=rx,tx_pct=100*v["dual_tx"]/n,
                     rx_pct=100*rx/n,peff_pct=100*sum(r[3] for r in slots)/sum(r[2]+r[3] for r in slots))
            ck=np.sum([e['checks'] for e,ms in es],axis=(0,1))
            cp='/'.join(f'{100*x/y:.2f}' if y else '—' for x,y in zip(ck[::2],ck[1::2]))
            timing=np.percentile([x for e,ms in es for m in ms for x in m if x>0],[50,95]).tolist()
            entry=dict(air=v,checks=ck.tolist(),cpu=timing,serial={})
            result[method+'/'+arm]=entry
            lines.append(f"|{method}|{arm}|{v['delivered']}/{v['tot_req']}|{v['p_vio_pct']:.2f}|{v['per_car_all_crit_pct']:.2f}|{v['u5']:.4f}|{cp}|{v['dual_tx']}/{v['dual_rx_slots']}|{timing[0]:.2f}/{timing[1]:.2f}|")
            for b in [5,10,20,50]:
                vals=[measure(run,b,1) for run in runs]
                entry['serial'][b]=vals
                rates=[x['crit_deliv_pct'] for x in vals]
                assert max(rates)<=v['crit_deliv_pct']
                delay=[x['delay_mean_ms'] for x in vals if x['delivered']]
                detail.append(f"|{method}|{arm}|{b}|{np.mean(rates):.2f} ({min(rates):.2f}–{max(rates):.2f})|{100-np.mean(rates):.2f}|{np.mean([x['u'] for x in vals]):.4f}|{np.mean(delay):.2f}|")
    lines+=['','## 串行 CPU 加空口','']+detail+['',
        '每槽实测决策墙钟时间加 1 ms，首次完整收到框或凸包才成功。成功均时为三轮条件均值的平均值。窗口外完成、窗口内解码失败、残片、未排期依次互斥归类，详见 summary.json 的 attribution。前者使用完整轨迹事后识别。各轮分母均为同一批需求。','',
        'raw.json.gz 保存权重哈希、逐需求事件、逐槽效用、比特及三轮时间。checks 依次为公共成功/尝试、私有成功/尝试，私有包含 SIC 条件。SS 逐槽效用、比特与首次完成时刻对齐 deadline3。','',
        '每槽 144 次复信道使用，目标错误预算 1e-5。正态近似容量阈值判定，不抽样残余误块，不含真实译码、排队、回传、反馈或计算导致的 CSI 老化。没有对每个应用需求提供 1e-5 保证。样本小，未做算法排名或独立泛化推断。','',
        '在原数据环境下使用 python -B -m downlink.urllc_joint_report 重建表格。仿真入口 python -B -m downlink.urllc_joint_dev 只在无 raw.json.gz 的独立副本运行。']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf8')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()

