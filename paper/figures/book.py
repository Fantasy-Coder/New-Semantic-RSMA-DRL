"""Prepare the Chinese reading copy, Markdown tables and IEEEtran snippets from exported CSV."""
from pathlib import Path
import csv
import io
import re
import statistics as stats

from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
TARGET = ROOT/"output/pdf/RSMA_V2X_Figures_CN.pdf"
TARGET.parent.mkdir(exist_ok=True,parents=True)
title = "面向 RSMA-V2X 网络的语义通信策略研究"
def read(key):
    with (D/"data"/(key+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def n(r,key,d=2):
    return f"{float(r[key]):.{d}f}" if r[key] else "—"

def cols(r,keys,d=2):
    return [n(r,key,d) for key in keys.split()]

def ms(r):
    return " / ".join(cols(r,"p50_ms p95_ms"))

methods=dict(zip(["Common","RSMA","heur95_K5r","bc_K5r","pair_v2_K2r","pair_v2_K5r"],
                 ["Common","Math","Heur95","BC","K2r","K5r"]))
def name(m):
    return methods.get(m,"Heur95" if m=="heur95" else m)

P=[]
hold="算法留出集   /   37 场景 · 185 快照"
dev="开发集   /   21 场景 · 105 快照"
def add(stem,scope,heading,lead,cap,ecap,table,headers,rows,notes,source):
    idx=len(P)+1
    stem=f"fig{idx:02}_{stem}"
    assert all(len(r)==len(headers) for r in rows)
    P.append(dict(locals()))

ab="unified_final37/part_ab_records.json"
c="unified_final37/part_c_records.json"
ff="urllc_joint_dev6/summary.json"
def bits(r,key):
    return f"{float(r[key+'_bit_per_snapshot'])/1000:.3f}"

add("semantic",hold,"分级语义表示与驾驶相关性",
    "分级表示提高五槽平均感知质量。加入驾驶相关性后，收益向近场转移。",
    "固定 RSMA 数学搜索。（a）四种表示的逐槽全环 IoU。（b）NoFB-Rel 减各对照的五槽平均 IoU，误差线为按场景配对的 95% 置信区间。",
    "Semantic representation under the same numerical RSMA solver. (a) Global IoU by slot. (b) Five-slot mean IoU differences, NoFB-Rel minus each baseline. Bars indicate paired 95\\% confidence intervals across 37 scenes.",
    "各表示的全环与近场 IoU 及空口发送量",
    ["语义策略","全环 (%)","近场 (%)","首槽全环 (%)","末槽全环 (%)","发送 (kbit/快照)"],
    [[r["method"],*cols(r,"global_pct near_pct slot1 slot5",3),bits(r,"air")] for r in read("01_semantic")],
    ["NoFB-Rel 相对压缩二维点集提高全环 IoU 4.320 个百分点，95% 置信区间为 [3.617, 5.023]。固定框在首槽略高，但后续改善有限。",
     "相对 NoFB-NoRel，加入驾驶相关性后，3–15 m 近场提高 0.507 个百分点，3–30 m 全环下降 0.514 个百分点。近场是全环的一部分。"],ab)

add("access",hold,"多址接入与组播复用",
    "相同语义策略下，RSMA 对单播基线的优势大于对逐槽切换的优势。",
    "固定 NoFB-Rel。（a）发送量与按接收车累计的完整交付量。（b）RSMA 减各接入基线的 IoU 差值及按场景配对的 95% 置信区间。",
    "Multiple access with NoFB-Rel. (a) Transmitted bits and completed payload summed over receivers. (b) IoU differences, RSMA minus each baseline, with paired 95\\% confidence intervals across 37 scenes.",
    "相同语义表示下的感知质量与比特量",
    ["接入方案","全环 (%)","近场 (%)","首槽全环 (%)","实发 (kbit)","有效 (kbit)"],
    [[r["method"],*cols(r,"global_pct near_pct slot1",3),bits(r,"air"),bits(r,"effective")] for r in read("02_access")],
    ["与 OMA-TDMA、SDMA 和双用户 NOMA 相比，RSMA 的全环 IoU 分别提高 2.732、2.503 和 2.052 个百分点。相对 Switch 的增量为 0.177 个百分点，95% 区间为 [0.071, 0.284]。",
     "每快照的公共载荷只发送一次，多车完成接收后分别计入有效交付。Switch 允许逐槽切换公共或私有传输，RSMA 允许同槽叠加。"],ab)

joint_names={"full_nofb":"完整方案","switch":"Switch","sdma":"SDMA","full_lvl4":"Full-2D-zlib"}
add("joint",hold,"独立训练的联合消融",
    "完整方案在 28 个场景优于 Switch，2 个持平，7 个落后。六个种子的平均差值均为正。",
    "完整方案与 Switch 的驾驶效用。（a）按六种子均值差升序排列的场景，虚线为总体均差。（b）各种子下完整方案减 Switch 的平均效用差。",
    "Joint ablation with independently trained policies. (a) Differences in $100J$ between the full system and Switch, averaged over six seeds and sorted by scene. The dashed line marks the mean. (b) Mean paired differences for each seed.",
    "相同训练预算和初筛候选上限下的四组独立策略",
    ["学习方案","100J","全环 (%)","近场 (%)","交付 (%)","双发 / 双收","P50 / P95 (ms)"],
    [[joint_names[r["method"]],n(r,"100J",4),*cols(r,"global_pct near_pct",3),n(r,"delivery_pct"),
      r["dual_tx"]+" / "+r["dual_rx"],ms(r)] for r in read("03_joint") if r["seed"]=="pooled"],
    ["完整方案采用分级语义、RSMA 和 BC 初始化的 PPO。相对 Switch，100J 增加 0.1132，95% 区间为 [0.0728, 0.1536]。全环与近场 IoU 分别提高 0.249 和 0.250 个百分点。",
     "四组各训练六个种子，初筛最多五个候选。双发与双收按各组 5,550 槽计数。完整方案比 Switch 多用 0.254 ms 中位决策时间。此处采用联合消融的三轮交错计时。"],"joint37/summary.json")

orig=[r for r in read("04_solvers") if r["arm"]=="orig"]
diff={r["comparator"]:r for r in read("paired37") if r["family"]=="solver"}
def fmtci(m):
    if m not in diff:
        return ["—","—","—"]
    r=diff[m]
    return [f"{float(r['mean']):+.4f}",f"[{float(r['lower95']):+.4f}, {float(r['upper95']):+.4f}]",
            "/".join(r[k] for k in "WTL")]

add("solvers",hold,"驾驶效用与在线决策耗时",
    "K5r 的平均效用高于强启发式。与数学搜索、纯 BC 的差值区间均包含零。",
    "常规装包下的求解器对比。（a）各求解器的活跃槽中位决策耗时。（b）K5r 减各基线的效用差及按场景配对的 95% 置信区间。",
    "Solver comparison with original packing. (a) Median active-slot decision latency. (b) Utility differences, K5r minus each baseline, with paired 95\\% confidence intervals across 37 scenes.",
    "K5r 相对各基线的场景配对差值与胜平负",
    ["求解器","100J","P50 / P95 (ms)","效用差","95% 置信区间","胜/平/负"],
    [[name(r["method"]),n(r,"100J",4),ms(r),*fmtci(r["method"])] for r in orig],
    ["Math 为近似数学搜索，Heur95 为高公共功率启发式。BC 为行为克隆。K2r 和 K5r 采用 BC 初始化与 PPO 微调，分别初筛至多 2 和 5 个候选，再对胜出的混合动作细化功率。",
     "K5r 相对 BC 的差值为 +0.0123。该区间仍包含零，无法单独确认 PPO 微调的收益。与数学搜索的差值同样不足以证明优越性或严格等效。"],c)

lat={(r["method"],r["cars"]):r for r in read("05_latency")}
add("latency",hold,"不同车辆数下的在线计算开销",
    "车辆数从 2 增至 5 时，数学搜索的中位耗时增至 224.42 ms，K5r 增至 3.41 ms。",
    "统一主实验的活跃槽计时。（a）不同车辆数的 P50，纵轴为对数刻度。（b）单槽耗时的经验累积分布，标记位于中位数附近。与 K5r 接近的 BC 数据列于表中。",
    "Single-thread CPU time in the held-out solver benchmark. (a) Median decision latency versus number of vehicles. (b) Empirical CDF over active slots. Markers indicate approximate medians. BC is tabulated separately for clarity.",
    "每个车数下的活跃槽 P50 / P95（毫秒）",
    ["求解器","2 车","3 车","4 车","5 车"],
    [[name(m),*[ms(lat[m,str(j)]) for j in range(2,6)]] for m in methods],
    ["按未取整的中位数计算，K5r 相对数学搜索整体加速 6.82 倍，五车约 65.74 倍。Heur95 的整体 P50 更低，为 1.52 ms。车数分组描述本批负载，不能据此推断算法复杂度阶数。",
     "同平台单线程 CPU、单快照决策，含首槽语义编码、候选选择、波束容量计算和封装。不含空口、感知前端、反馈、排队与车端处理。图 3 使用另一批计时。"],c)

q={(r["method"],r["arm"]):r for r in read("06_qos")}
def qrow(m):
    x,y=[q[m,arm] for arm in ("orig","lexico_s5")]
    misses=lambda r:sum(int(r[k]) for k in ["unscheduled","lost","partial_box","partial_hull"])
    return [name(m),n(x,"slot5_pct"),n(y,"slot5_pct"),n(x,"car_all_pct"),n(y,"car_all_pct"),f"{misses(y)} / {y['requests']}"]

add("qos",hold,"末槽保护与关键语义交付",
    "K5r 的五槽关键需求交付率由 96.97% 升至 99.76%，逐车全收率由 89.14% 升至 99.17%。",
    "末槽优先完成关键记录的效果。（a）关键需求漏交率。（b）有需求车辆中未全部收齐的比例。两项均越低越好。此处仅计五个空口时隙。",
    "Final-slot priority for critical records over five air slots. (a) Unmet request rate. (b) Fraction of requesting vehicles with incomplete delivery. Lower is better.",
    "常规装包与末槽保护的汇总比例（%）",
    ["求解器","交付·原","交付·保护","全收·原","全收·保护","保护后漏交 / 需求"],
    [qrow(m) for m in methods],
    ["K5r 在六种子下完成 13,420 / 13,452 个需求实例。合并计数提高 2.79 个百分点。按 37 个场景等权配对，平均提高 2.56 个百分点，95% 区间为 [1.18, 3.93]。",
     "末槽保护先比较完成的关键记录数，再比较感知收益。K5r 的 100J 变化为 −0.0010，95% 区间为 [−0.0039, 0.0020]。保护规则也改善了其他方法的交付。"],c)

add("fbl",dev,"有限码长规划与短包解码",
    "把短包门限前置到规划环节后，K5r 的私有流通过率从 32.87% 回升至 90.32%。",
    "K5r 在三种容量口径下的表现。（a）公私流解码门限通过率与五槽关键需求交付率。（b）各槽结束时的驾驶效用。所有方案均启用末槽保护。",
    "Finite-blocklength (FBL) evaluation of K5r on 21 development scenes. (a) Common and private decoding-check pass rates and critical delivery. (b) Slot utility. SS uses Shannon planning and checks, SF uses Shannon planning and FBL checks, and FF uses FBL throughout.",
    "三种求解器在不同规划与接收门限下的五槽结果",
    ["求解器","口径","100J","公共 (%)","私有 (%)","交付 (%)","成功 / 需求"],
    [[name(r["method"]),r["regime"],n(r,"100J",4),*cols(r,"common_pass_pct private_pass_pct delivery_pct"),
       r["delivered"]+" / "+r["requests"]] for r in read("07_air")],
    ["SS 全程使用香农容量。SF 按香农容量规划、按短包门限接收。FF 在规划、细化与接收中均采用有限码长近似。K5r 从 SF 改为 FF 后，100J 提高 1.1768，21 个场景均有改善。",
     "每槽 144 次复信道使用，目标错误预算为 十万分之一。K5r 的 FF 有 9 次漏交，涉及两个不同的车–目标记录。通过率描述仿真门限检查，未实测编码器误块率。"],ff)

dead={(r["method"],int(r["budget_ms"])):r for r in read("08_deadlines")}
budgets=[5,10,20,50]
mair=["Common","heur95","K5r"]
add("deadlines",dev,"计算开销与短包截止违约",
    "10 ms 内，Common 交付率最高。放宽至 50 ms 后，K5r 完成 99.90% 的关键需求。",
    "有限码长规划与接收（FF）。（a）关键需求违约率，对数纵轴。（b）截止时刻效用。阶梯线由三轮逐槽完成时间重建，标记对应 5、10、20 ms，50 ms 结果见表。",
    "FBL planning and checks on 21 development scenes. (a) Critical-request deadline violations on a logarithmic axis. (b) Utility at the deadline. Empirical steps pool three timed runs with serial CPU and air costs. Markers denote 5, 10, and 20 ms.",
    "按时交付率（%）与截止时刻驾驶效用（放大 100 倍）",
    ["预算 (ms)","Common (%)","Heur95 (%)","K5r (%)","Common 效用","Heur95 效用","K5r 效用"],
    [[str(b),*[n(dead[m,b],"delivery_pct") for m in mair],*[n(dead[m,b],"100JD",4) for m in mair]] for b in budgets],
    ["每槽依次累计单线程决策时间和 1 ms 空口时间。需求首次完整交付晚于截止时刻或始终未交付，均计违约。效用取截止前最后完成槽的值，首槽未完成时为零。",
     "10 ms 下 K5r 与 Heur95 的按时交付率分别为 85.86% 和 93.28%。20 ms 下 K5r 的截止效用略高于 Heur95，但交付率仍略低。该口径未包含完整协议链路时延。"],"urllc_joint_dev6/raw.json.gz")

sh={(r["method"],int(r["budget_ms"])):r for r in read("09_shannon")}
add("budget",dev,"候选预算与窗口平均效用",
    "10 ms 下，K2r 的平均交付率略高于 K5r，两者的三轮计时范围有较大重叠。",
    "含计算与空口耗时的香农容量对照。（a）关键需求按时交付率。（b）预算窗口内按时间积分的平均效用。横轴按对数刻度排列，连线仅连接四个实测预算点。",
    "Shannon-based timing sensitivity on 21 development scenes. (a) Critical delivery. (b) Time-averaged utility over the deadline window. Lines connect four measured budgets on a logarithmic axis. BC is included in the accompanying table.",
    "三轮平均交付率（%）及 10 ms 交付率波动范围",
    ["求解器","5 ms","10 ms","20 ms","50 ms","10 ms 范围 (%)","10 ms 窗口效用"],
    [[name(m),*[n(sh[m,b],"delivery_pct") for b in budgets],"–".join(cols(sh[m,10],"min_pct max_pct")),n(sh[m,10],"area",4)]
     for m in ["Common","heur95","RSMA","BC","K2r","K5r"]],
    ["在 10 ms 预算下，K2r 和 K5r 分别交付 81.14% 和 79.99% 的需求，均低于 Heur95。表中范围为三轮最小值至最大值。不能由三轮均值断言某种配置稳定占优。",
     "窗口效用按各槽完成后维持的时间加权，再乘 100。图 8 与图 9 分属两批 CPU 计时，容量模型也不同，不能将它们的交付率差额归因于有限码长。"],"deadline3/metrics.json")

hist=read("10_ppo")
def batch(i):
    rs=[r for r in hist if i<=int(r["batch"])<i+4]
    assert len(rs)==24
    av=[stats.mean(float(r[k]) for r in rs) for k in ["sample_100J","greedy_100J"]]
    count=[sum(float(r["count_"+k]) for r in rs) for k in "CPM"]
    return [f"{i}–{i+3}",*[f"{x:.4f}" for x in av],f"{av[0]-av[1]:+.4f}",*[f"{100*x/sum(count):.2f}" for x in count]]

add("training","训练集   /   7 场景 · 35 快照","配对 PPO 的训练轨迹",
    "训练期间三种模式都被采样。两条效用曲线随批次同步波动。",
    "行为克隆初始化后的 24 批 PPO 更新。（a）每批更新前的采样策略与同策略贪心参考，六种子平均，未平滑。（b）合并六种子的采样模式计数占比。",
    "PPO fine-tuning after behavior cloning on seven training scenes. (a) Unsmoothed sampled and greedy-reference utility before each update, averaged across six seeds. (b) Sampled mode frequencies pooled over seeds. C, P, and M denote common, private, and mixed modes.",
    "每四个连续更新批次的训练统计",
    ["批次","采样 100J","贪心 100J","采样减贪心","C (%)","P (%)","M (%)"],
    [batch(i) for i in range(1,25,4)],
    ["每个种子每批采样 24 个回合。贪心参考由当前策略在同一批快照与信道上产生。批次内容随更新变化，曲线起伏不能直接解释为部署性能的变化。",
     "C、P、M 分别代表采样的公共、私有和混合模式。采样动作可能因装包和解码条件改变实际交付。部署时的双发、双收和有效载荷另见图 11，PPO 相对 BC 的配对结果见图 4。"],"watch12, watch13, watch26 / train{0..5}.json")

def streamrow(r):
    a,b,d=[int(r[k]) for k in ("dual_tx","dual_rx","total_slots")]
    p=float(r["private_pct"])
    return [name(r["method"]),str(d),f"{a} / {b}",f"{100*a/d:.2f}",f"{100*b/d:.2f}",f"{100-p:.2f}",f"{p:.2f}"]

add("streams",hold,"公私流的实际发送与有效交付",
    "K5r 在 41.66% 的时隙同时发送公私流，私有流贡献了 22.73% 的完整交付比特。",
    "常规装包下的实际公私流使用。（a）公私流均有发送比特、均有接收比特的时隙比例。（b）各流在完整交付比特中的占比，数字标出私有流百分比。",
    "Realized stream use over 37 algorithm holdout scenes with original packing. (a) Fractions of all slots with nonzero transmitted or received bits on both streams. (b) Composition of completed payload. Labels indicate the private share in percent.",
    "常规装包下的双流槽数与完整交付构成",
    ["求解器","总时隙","双发 / 双收","双发 (%)","双收 (%)","公共 (%)","私有 (%)"],
    [streamrow(r) for r in orig],
    ["每种确定性基线包含 925 个时隙。学习策略合并六个冻结种子，共 5,550 个时隙。分母包含非活跃槽，比较不同方法时应看比例。",
     "双收指同一时隙内公共流与私有流各有接收比特，不要求两流由同一辆车接收。右图只计入最终完成语义记录的有效比特，不能把 22.73% 解释为私有功率比例。"],c)

for key,font in [("Y","msyh.ttc"),("B","msyhbd.ttc"),("A","arial.ttf")]:
    fm.registerFont(TTFont(key, "C:/Windows/Fonts/"+font))

w,h=A4
x=(w-7.16*72)/2
width=w-2*x
ink="#162535"
muted="#475a6b"
accent="#005c90"
def size(s,f="Y",pt=10):
    return fm.stringWidth(s,f,pt)

def put(c,y,s,pt=10,f="Y",color=ink,xx=x,side="left"):
    bad={ch for ch in s if not fm.getFont(f).face.charToGlyph.get(ord(ch))}
    assert not bad,(s,bad)
    c.setFillColor(HexColor(color))
    c.setFont(f,pt)
    {"left":c.drawString,"mid":c.drawCentredString,"right":c.drawRightString}[side](xx,y,s)

def rule(c,y,th=.55,color=muted):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(th)
    c.line(x,y,w-x,y)

def lines(c,y,s,pt,dy,xx=x,mw=width,color=ink):
    line=""
    for unit in re.findall(r"[a-zA-Z0-9+.%,−/–\-_]+|.",s):
        if size(line+unit,pt=pt)>mw and unit not in "。，、）]%":
            put(c,y,line.rstrip(),pt,"Y",color,xx)
            y-=dy
            line=""
        line=(line+unit).lstrip()
    if line:
        put(c,y,line,pt,"Y",color,xx)
        y-=dy
    return y

def tablepage(c,p):
    i=p["idx"]
    put(c,802,title,9,"Y",muted)
    put(c,802,p["scope"],9,"Y",muted,w-x,"right")
    rule(c,789)
    put(c,753,f"{i:02}",21,"B",accent)
    put(c,753,p["heading"],19,"B",ink,x+44)
    assert lines(c,726,p["lead"],10.7,15,color=muted)>=708,p["lead"]
    put(c,477,"图 "+str(i),9.7,"B",accent)
    bottom=lines(c,477,p["cap"],9.6,15,x+37,width-38,muted)
    assert bottom>=430
    put(c,413,"表 "+str(i),10.3,"B",accent)
    put(c,413,p["table"],10.3,"B",ink,x+37)
    rows=[p["headers"],*p["rows"]]
    rowh=min(25,207/len(rows))
    fs=9.5
    def font(r,k,st):
        return "Y" if not r or not k or any(ord(ch)>255 and ch not in "–—" for ch in st) else "A"
    while True:
        needs=[max(size(st,font(r,k,st),fs if not r else fs+.4) for r,st in enumerate(col)) for k,col in enumerate(zip(*rows))]
        slack=(width-sum(needs))/(len(needs)-1)
        if slack>11:break
        fs-=.1
        assert fs>=8.4,needs
    top=398
    rule(c,top,1,ink)
    for r,row in enumerate(rows):
        pos=x
        for k,st in enumerate(row):
            if k:pos+=slack
            put(c,top-rowh*(r+.5)-3.4,st,fs if not r else fs+.4,font(r,k,st),ink,
                pos+(needs[k]/2 if k else 0),"mid" if k else "left")
            pos+=needs[k]
        if not r:rule(c,top-rowh,.5)
    end=top-len(rows)*rowh
    rule(c,end,1,ink)
    y=min(209,end-27)
    for note in p["notes"]:
        y=lines(c,y,note,10.1,16)
        y-=10
    assert y>=47,(i,y)
    rule(c,54,.45)
    put(c,35,"thesis-freeze-v1    /    "+p["source"],8.3,"A",muted)
    put(c,35,f"{i:02}   /   {len(P):02}",9,"A",accent,w-x,"right")
    c.showPage()

def book():
    buf=io.BytesIO()
    base=canvas.Canvas(buf,pagesize=A4,invariant=1)
    for p in P:
        tablepage(base,p)
    base.save()
    writer=PdfWriter()
    writer.add_metadata({"/Title":title,"/Subject":"实验图表与配对比较","/Author":"RSMA-V2X"})
    for i,page in enumerate(PdfReader(str(D/"model.pdf")).pages):
        writer.add_page(page)
        writer.add_outline_item(["M1 感知与目标","M2 无线与交付","M3 求解与评价"][i],i)
    for p,page in zip(P,PdfReader(buf).pages,strict=True):
        fig=PdfReader(str(D/"cn"/(p["stem"]+".pdf"))).pages[0]
        assert abs(float(fig.mediabox.width)-width)<.1
        page.merge_translated_page(fig,x,502)
        writer.add_page(page)
        writer.add_outline_item(f"{p['idx']:02}  "+p["heading"],p["idx"]+2)
    with TARGET.open("wb") as out:
        writer.write(out)


# English three-rule tables use the same rounded cells as the Chinese reading copy.
en_tables=[
("Semantic representation with numerical RSMA scheduling on 37 scenes",
 r"Policy|Global (\%)|Near (\%)|Slot 1 global (\%)|Slot 5 global (\%)|TX (kbit/snapshot)"),
("Multiple access with NoFB-Rel on 37 scenes. Data volumes are per snapshot",
 r"Access|Global (\%)|Near (\%)|Slot 1 global (\%)|TX (kbit)|Delivered (kbit)"),
("Independently trained joint ablations on 37 scenes. Dual counts cover 5550 slots per arm",
 r"System|$100J$|Global (\%)|Near (\%)|Delivery (\%)|Dual TX/RX|P50/P95 (ms)"),
("Paired solver comparisons over 37 scenes. Differences are K5r minus the listed solver",
 r"Solver|$100J$|P50/P95 (ms)|$\Delta(100J)$|95\% CI|Wins/ties/losses"),
("Active-slot decision latency by vehicle count on 37 scenes. Entries are P50/P95 in ms",
 r"Solver|2 vehicles|3 vehicles|4 vehicles|5 vehicles"),
("Pooled critical delivery and all-demands-met rates with final-slot priority on 37 scenes. Rates in percent",
 r"Solver|Delivery, base|Delivery, priority|All, base|All, priority|Misses/requests, priority"),
("Five-slot short-packet evaluation on 21 development scenes. Common and private columns give decoding-check pass rates",
 r"Solver|Regime|$100J$|Common (\%)|Private (\%)|Delivery (\%)|Delivered/total"),
("Serial CPU and air latency with FBL planning and checks on 21 development scenes. Delivery and deadline utility",
 r"$D$ (ms)|Common (\%)|Heur95 (\%)|K5r (\%)|Common $100J_D$|Heur95 $100J_D$|K5r $100J_D$"),
("Shannon planning on 21 development scenes. Delivery in percent and the range over three timed runs",
 r"Solver|5 ms|10 ms|20 ms|50 ms|10-ms range|$100\bar U_D$ at 10 ms"),
("PPO training statistics over consecutive four-batch windows, pooled across six seeds",
 r"Batches|Sampled $100J$|Greedy $100J$|Difference|C (\%)|P (\%)|M (\%)"),
("Realized dual-stream operation and shares of completed payload on 37 scenes",
 r"Solver|Slots|Dual TX/RX|TX (\%)|RX (\%)|Common (\%)|Private (\%)")
]

def tex_tables():
    def val(s):
        if s=="完整方案":return "Full system"
        if s=="—":return "---"
        if s.startswith(("[","+","-")):return "$"+s+"$"
        return s.replace("–","--")
    tex=["% IEEEtran double-column tables. Only standard LaTeX commands are used."]
    for p,(cap,head) in zip(P,en_tables,strict=True):
        fields=head.split("|")
        assert len(fields)==len(p["headers"])
        rows=[" & ".join(val(s) for s in r)+r" \\" for r in p["rows"]]
        tex.append("\n".join([r"\begin{table*}[!t]",r"\caption{"+cap+"}",
            r"\label{tab:rsma-"+p["stem"][6:]+"}",r"\centering\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",r"\renewcommand{\arraystretch}{1.15}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l"+"c"*(len(fields)-1)+"@{}}",
            r"\hline"," & ".join(fields)+r" \\",r"\hline",*rows,r"\hline",
            r"\end{tabular*}",r"\end{table*}"]))
    (D/"ieee_tables.tex").write_text("\n\n".join(tex)+"\n",encoding="ascii")

def documents():
    text=[f"""# {title}

[打开中文图表册](../../output/pdf/RSMA_V2X_Figures_CN.pdf) · [论文建模与实验记录](../../THESIS_MODEL_RESULTS_CN.md) · [配对差值及区间](data/paired37.csv) · [原始数据版本与校验值](data/sources.csv)

[系统建模与公式 M1–M3](model.pdf) 与图表册前三页均由项目建模总记录生成。

## 论文用图顺序

- **主体**用图 1–6 依次回答语义表示、接入方式、联合消融、效用与耗时、车辆规模和关键业务保护。版面有限时，正文保留图 1–4 和 6，图 5 及表 5 可移至复杂度分析。
- **可靠性与时延边界**用图 7–8。图 9 补充比较两种候选预算，采用单独一批香农容量计时。图 10 为训练日志，图 11 核对实际双流使用，适合放在算法分析或附录。
- 每图均提供 [中文](cn/) 和 [英文](en/) 文件。PDF 可直接嵌入 LaTeX，SVG 适合插入 Word，600 dpi PNG 适合兼容性受限的编辑器。选一种格式即可。图内仅保留子图编号，图题放在图下方，表题放在表上方。
- 按 [IEEE Author Center 的图形说明](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/improve-your-graphics/) 采用跨双栏 7.16 英寸宽图，成图高 2.85 英寸。刻度约 9.3 pt，轴标签 10 pt。颜色辅以点型、线型或填充纹理。按双栏宽度使用，勿直接压缩至 3.5 英寸单栏。
- [IEEEtran 英文插图代码](ieee_figures.tex) 依赖 graphicx。将 en 文件夹放在论文主文件旁，按需选取相应的 figure* 环境。[英文三线表代码](ieee_tables.tex) 可按需插入。中文表格数值可从本页复制，未取整的源数见 [data](data/)。

## 统计方法与编号

- 使用 Git 标签 `thesis-freeze-v1` 所指提交 `826903fc9c6e21e752eccb89ceaf0a25af97114f`。37 场景为算法留出集。联合消融属于在同一批已查看场景上的补充验证。开发集和训练日志不能当作独立留出证据。
- $100J=100\\sum_{{t=1}}^5 U_t/5$。IoU 与交付率标为百分数，差值用百分点。独立比较单位为场景，将同场景五个快照和对应种子合并后配对。图 1、2、4 的横线为双侧 95% 配对 t 区间 $\\bar d\\pm t_{{0.975,36}}s_d/\\sqrt{{37}}$，未经多重检验调整。胜平负阈值为 $10^{{-12}}$。零差值位于区间内表示尚未确认方向，不能宣称等效。
- 关键需求按车–目标计数。表 6 与图 8 合并需求分子和分母，逐车全收按有需求的车辆实例计数。相同目标跨种子和计时轮次的重复不增加独立场景数。双流占比包含非活跃槽，耗时分位数只统计活跃槽。
- 标签 Math 表示 RSMA 数学近似搜索，Heur95 表示 `heur95_K5r`，BC 表示 `bc_K5r`，K2r / K5r 表示 `pair_v2_K2r` / `pair_v2_K5r`。图 3 中完整方案与 Switch 的中位耗时差为 2.0003 − 1.7466 = 0.2537 ms。图 3 与图 4–5 的计时来自各自同轮对照，不可混算。后者按未取整的五车中位数 $224.4174/3.4137=65.7402$，旧稿按已显示的 $224.42/3.41$ 计算约 65.8 倍。
- 截止曲线用 $T_t=\\sum_{{i=1}}^t(\\tau_i^{{\\rm CPU}}+1\\,\\mathrm{{ms}})$。需求首次完成时刻记为 $T_r$，从未完成取 $+\\infty$。违约率为 $\\sum_r \\mathbf{{1}}\\{{T_r>D\\}}/N$。$J_D$ 表示截止时刻最近一次更新后的效用，$\\bar U_D=D^{{-1}}\\int_0^D U(t)\\,dt$ 为窗口时间平均值。首槽完成前取零。图 8 从冻结原始时间戳逐事件还原，并与 5、10、20、50 ms 报表对账，未作时间插值或曲线拟合。
- 图表仅补充已有轨迹的统计分析。训练数据、模型、权重、候选数、截止预算、信道和实验协议均保持冻结。图 1–2 用数学搜索做单项消融，图 3 则为独立训练的联合消融，二者的 Switch 和 Full-2D-zlib 不应混排。图 7–8 中，单槽目标错误预算用于有限码长近似解码门限，未对通过门限的包再抽样注入残余误块。"""]
    tex=[r"% Include graphicx. Put en/ next to the main .tex file. Choose the figures you need."]
    for p in P:
        stem=p["stem"]
        i=p["idx"]
        text.extend([f"## 图 {i}　{p['heading']}",f"**{p['scope']}**　{p['lead']}",
                     f"![{p['heading']}](cn/{stem}.png)",f"图 {i}　{p['cap']}",
                     f"[中文 PDF](cn/{stem}.pdf) · [中文 SVG](cn/{stem}.svg) · [英文 PDF](en/{stem}.pdf) · [英文 SVG](en/{stem}.svg)",
                     f"**表 {i}　{p['table']}**",
                     "\n".join("| "+" | ".join(row)+" |" for row in [p["headers"],["---"]+[ "---:" ]*(len(p["headers"])-1),*p["rows"]]),
                     *p["notes"],f"数据出自 `downlink/audit/{p['source']}`。"])
        tex.append("\n".join([r"\begin{figure*}[!t]",r"  \centering",
                               r"  \includegraphics[width=\textwidth]{en/"+stem+".pdf}",
                               r"  \caption{"+p["ecap"]+"}",r"  \label{fig:rsma-"+stem[6:]+"}",r"\end{figure*}"]))
    text.append(r"""## 重新生成图表

在包含冻结标签的仓库根目录运行以下命令。Windows 需要 Times New Roman、宋体、微软雅黑和 Arial 字体。参考环境为 Python 3.12、NumPy、SciPy、Matplotlib 3.9、ReportLab 4.4 和 pypdf 6.10。核验脚本另用 PyMuPDF 与 Pillow。各脚本可分别在不同的 Python 环境运行。

```powershell
python -B paper/figures/draw.py
python -B paper/figures/book.py
python -B paper/figures/verify.py
```

在仓库内用 `python -B paper/figures/verify.py --zip` 将图表和 13 份原始绘图输入打包。独立压缩包解压后无需 Git，在解压根目录将第一条命令改为 `python -B paper/figures/draw.py --archive`，按清单校验原始记录。压缩包仅含制图所需的实验记录，建模文档中指向完整项目的其余链接需在仓库中打开。

`records.py` 从 Git 读取冻结记录，自动导出 CSV 并检查场景划分、参照指标、计数与截止曲线。`draw.py` 输出 11 组中英文图，可追加图号仅重绘选中图。`book.py` 从 CSV 和矢量图生成本页、插图及三线表代码和带书签的中文 PDF。独立图 11 复用 `04_solvers.csv`。数据文件名以图号开头，`paired37.csv` 集中收录留出集配对统计。`03_scene.csv` 可将图 3 的排序位置还原为具体场景编号。""")
    (D/"README.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")
    (D/"ieee_figures.tex").write_text("\n\n".join(tex)+"\n",encoding="ascii")

if __name__=="__main__":
    book()
    documents()
    tex_tables()
    print(TARGET)
