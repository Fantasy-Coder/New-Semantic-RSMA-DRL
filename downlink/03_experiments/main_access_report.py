"""Render primary comparisons from saved results only."""
import json,gzip,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
A=Path(__file__).resolve().parents[1]/'audit'
D=A/'main_access'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
label={'OMA':'OMA-TDMA','N':'NOMA-2U','sdma':'SDMA','full_nofb':'RSMA'}
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9.5,'pdf.fonttype':42,'svg.fonttype':'path','xtick.direction':'in','ytick.direction':'in','axes.linewidth':.7})
blue='#005c99'
def draw(out,lang):
    zh=lang=='cn'
    fig,(a,b)=plt.subplots(1,2,figsize=(7.16,3.05))
    fig.subplots_adjust(left=.079,right=.985,top=.83,bottom=.23,wspace=.32)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dddddd',lw=.45)
        ax.set_xticks(range(4),['OMA','NOMA','SDMA','RSMA'])
    for ax,key,ylabel in [(a,'U','驾驶效用 (100J)' if zh else 'Driving utility (100J)'),(b,'ms','决策耗时 (ms)' if zh else 'Decision latency (ms)')]:
        ax.set_ylabel(ylabel)
        if key=='U':
            v=[out[k][key] for k in label]
            bars=ax.bar(range(4),v,width=.6,color=['#d1dce2']*3+[blue],edgecolor='black',lw=.6)
            ax.bar_label(bars,fmt='%.3f',padding=3,size=9)
            ax.set_ylim(0,6)
        else:
            for i,tag in enumerate(['P50','P95']):
                vs=[out[k][key][i] for k in label]
                bars=ax.bar(np.arange(4)+(i-.5)*.36,vs,width=.34,fc=blue if i==0 else 'white',ec=blue if i==0 else '#333333',hatch=None if i==0 else '///',lw=.7,label=tag)
            ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
            ax.set_ylim(bottom=0)
    for ax,tag in zip((a,b),'ab'):ax.text(.5,-.29,'('+tag+')',transform=ax.transAxes,ha='center')
    for ext in ['pdf','svg','png']:fig.savefig(D/f'access_{lang}.{ext}',dpi=600)
    plt.close(fig)

def report():
    lines=['# 面向 RSMA-V2X 网络的语义通信策略研究','',
    '## 一　语义表示对比','',
    '37 个算法留出场景上，两组均用 RSMA 和各自独立训练的 BC+PPO。完整二维点集采用 5 cm 量化、排序、差分与 zlib 压缩。分级表示的全环 IoU 从 51.686% 提高到 56.202%，近场从 56.626% 提高到 59.015%。全环配对差为 +4.516 个百分点，95% 区间为 [3.805, 5.228]。数据来自 [原独立训练联合对照](../joint37/summary.json)。',
    '','## 二　相同分级语义与 BC+PPO 训练流程下的多址对比','',
    '![多址主对照](access_cn.png)','',
    '（a）五槽平均驾驶效用乘 100。（b）同批单线程 CPU 活跃槽决策时间，包含首槽编码与封装，不含空口和接收端处理。图中 OMA 为时分单车传输，NOMA 为双用户功率域叠加并允许单用户回退。']
    csvrows=[]
    for tag,title in [('confirm','37 场景补充验证'),('dev','21 场景开发核验')]:
        x=read(D/(tag+'.json'))
        lines+=['','### '+title,'','|方式|100J|全环 IoU %|近场 IoU %|关键交付 %|P50 / P95 ms|','|---|---:|---:|---:|---:|---:|']
        rows=[]
        for s in range(6):
            with gzip.open(D/f'{tag}{s}.json.gz','rt') as f:rows+=json.load(f)
        for k,m in label.items():
            r=x[k]
            lines.append(f"|{m}|{r['U']:.4f}|{r['glob']:.3f}|{r['near']:.3f}|{r['delivery']:.2f}|{r['ms'][0]:.2f} / {r['ms'][1]:.2f}|")
            csvrows.append([tag,m,r['U'],r['glob'],r['near'],r['delivery'],*r['ms'],*r['seeds']])
        lines+=['','|RSMA 减对照|100J 差 [95% CI]|全环差 [95% CI]，百分点|近场差 [95% CI]，百分点|效用胜/平/负|','|---|---:|---:|---:|---:|']
        for k in list(label)[:-1]:
            avg,lo,hi,w,l=x[k]['RSMA_minus']
            entries=[f'{v:+.4f} [{a:+.4f}, {b:+.4f}]' for v,a,b in zip(avg,lo,hi)]
            lines.append('|'+label[k]+'|'+'|'.join(entries)+f'|{w[0]}/{len(set(r[2] for r in rows))-w[0]-l[0]}/{l[0]}|')
        lines.append('')
        for k in ['OMA','N']:
            rs=[r for r in rows if r[0]==k]
            acts=np.array([a for r in rs for a in r[3][6]])
            n=sum(len(r[4]) for r in rs)//(3 if tag=='confirm' else 1)
            lines.append(f'{label[k]} 共 {len(acts)} 槽，活跃 {n} 槽，单车实际发送 {sum((acts>=0)&(acts<5))} 槽，双用户实际发送 {sum(acts>=5)} 槽，活跃空发 {n-sum(acts>=0)} 槽。')
            lines.append('')
        if tag=='confirm':
            for la in ['cn','en']:draw(x,la)
    lines+=['## 三　同一语义和 RSMA 下的求解方法对比','',
    '沿用[冻结求解器主实验](../unified_final37/summary.json)的常规装包结果。数学近似搜索和 BC+PPO 混合求解器的 100J 分别为 4.9812 与 4.9923，配对差 +0.0111，95% 区间为 [−0.0126, +0.0347]。同轮中位耗时分别为 21.48 和 3.15 ms，学习方案加速 6.82 倍。不能据此认定 PPO 单独提高效用。此处不混用第二节的计时。',
    '','## 实验口径','',
    '- 每组均采用原六维路侧预测、相同信道、五槽目标与常规装包。7 个训练场景共 35 个快照，六次教师信道抽样，BC 50 轮，配对 PPO 每种子 24 批、每批 24 回合，取种子 0–5 的末轮。SDMA、RSMA 复用冻结权重，OMA、NOMA 独立训练。各接入方式使用适配的动作头，比较的是整套实现。',
    '- OMA 每槽由网络直接选一辆车，按原单用户 MRT 分配功率。若保留五个候选会覆盖所有车辆，因而这里采用单选。NOMA 对单车和有序用户对的六档功率联合打分，弱用户功率比例取 0.55、0.65、0.75、0.85、0.90、0.95，最多五项送入装包器。沿用原物理内核批算所有候选容量，计时包含这部分计算。NOMA 的双用户传输不计作 RSMA 公私双流。',
    '- SDMA 最多五个私有候选，RSMA 包含纯公共候选并允许混合功率细化。各方案的动作和验证开销不同。若需单独比较接入机制，请同时引用原数学求解的多址表。不能把全差额归因于接入方式。',
    '- 先开发集后 37 场景，已查看过的算法留出集用于补充验证。每场景五帧与六种子先平均，再按场景配对计算双侧 95% t 区间，未校正多重比较。交付率合并需求数。开发集计时一轮，37 场景三轮轮换顺序并检查指标一致性，重复计时不扩大统计样本。',
    '- 复现顺序为 python -B -m downlink.main_access train OMA、同命令 train N、python -B -m downlink.main_access_eval dev、同命令 confirm、python -B -m downlink.main_access_report。需要原数据与训练缓存。在独立副本使用空输出目录。每条压缩记录依次保存方法、种子、场景、指标、活跃耗时与帧号。指标为效用、全环、近场、交付数、需求数、双用户或双流槽数，新方案另附逐槽动作编号。']
    (D/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    with (D/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('split access U100 global near delivery P50 P95 seed0 seed1 seed2 seed3 seed4 seed5'.split());w.writerows(csvrows)
if __name__=='__main__':report()
