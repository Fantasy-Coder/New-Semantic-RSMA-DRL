"""IEEE-size bilingual, vector-first plots. Run with python -B paper/figures/draw.py."""
import os
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import font_manager
from records import (np, OUT, panels, sem, ma, ci, order, scene_diff, joint, arms,
                     methods, names, times, by_n, u, sol, common, math, k5, k2, heur, bc,
                     rt, slots, curves, ff_methods, hist, budgets, sh_rows, c as trajectories, STAMP)
import sys
os.environ["SOURCE_DATE_EPOCH"]=STAMP  # reproducible date of the archived dataset

# Palette also differentiated by shape, dashes, hatching or direct labels.
blue,red,green,black,purple="#005C99","#BA4500","#007960","#262626","#794686"
pal=[blue,red,green,black,purple]
markers=["o","s","^","D","v"]
lines=["-","--","-.",(0,(1,1.55)),(0,(6,2,1,2,1,2))]
S=np.arange(1,6)
W=7.16
H=2.85
stems=["semantic","access","joint","solvers","latency","qos","fbl","deadlines","budget","training","streams"]
mpl.rcParams.update({"font.family":["Times New Roman","SimSun"],"font.size":9.5,
    "axes.labelsize":10,"axes.labelpad":3.5,"xtick.labelsize":9.3,"ytick.labelsize":9.3,
    "axes.linewidth":.7,"axes.edgecolor":"#252525","axes.axisbelow":True,
    "xtick.direction":"in","ytick.direction":"in","xtick.major.width":.7,"ytick.major.width":.7,
    "xtick.major.size":3,"ytick.major.size":3,"xtick.minor.size":1.5,"ytick.minor.size":1.5,
    "legend.frameon":False,"legend.fontsize":9.1,"legend.borderpad":.15,"legend.handlelength":2,
    "legend.columnspacing":1.1,"legend.handletextpad":.5,"legend.labelspacing":.3,
    "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"path","svg.hashsalt":"rsma-v1",
    "mathtext.fontset":"stix","hatch.linewidth":.5,"path.simplify":False})
for family in ["Times New Roman","SimSun"]:
    font_manager.findfont(family,fallback_to_default=False)


def L(zh,en):
    return zh if lang=="cn" else en


def pair(left=.085,end=.461,start=.59,right=.981,top=.806,bottom=.235):
    f=plt.figure(figsize=(W,H))
    ax=[f.add_axes((x,bottom,y-x,top-bottom)) for x,y in [(left,end),(start,right)]]
    for i,a in enumerate(ax):
        a.grid(axis="y",color="#d7dadd",lw=.5)
        f.text((.25,.75)[i],.038,("(a)","(b)")[i],ha="center",va="center",size=10)
    return f,*ax


def key(i,label,ls=True):
    return Line2D([],[],label=label,**style(i,ls))


def style(i,ls=True):
    return dict(color=pal[i],marker=markers[i],ls=lines[i] if ls else "none",
                lw=1.22,ms=4.8,mew=1,mfc=pal[i] if i==0 else "white")


def legend(ax,handles,cols=2,**kw):
    return ax.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,1.013),ncol=cols,**kw)


def linekey(ax,labels,inds):
    legend(ax,[key(i,s) for i,s in zip(inds,labels)],2)


def centerlegend(f,handles,n):
    f.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.99),ncol=n)


def rowaxis(ax,labs):
    ax.grid(False)
    ax.grid(axis="x",color="#d7dadd",lw=.5)
    ax.set_yticks(range(len(labs)),labs)
    ax.tick_params(axis="y",length=0)
    ax.set_ylim(len(labs)-.45,-.55)


def forest(ax,labs,vals,xlim,xt):
    rowaxis(ax,labs)
    ax.axvline(0,color="#333333",lw=.85,ls="--")
    assert all(xlim[0] < d[1] <= d[2] < xlim[1] for v in vals for d in v)
    for i,v in enumerate(vals):
        for j,d in enumerate(v):
            mean,lo,hi=d[:3]
            ax.errorbar(mean,i+(.28*(j-.5) if len(v)>1 else 0),xerr=[[mean-lo],[hi-mean]],
                        capsize=2.2,elinewidth=1,**style(j,False))
    ax.set(xlim=xlim,xticks=xt)


def diff(ax,ms,ref,labs,lims,xt):
    forest(ax,labs,[[ci(a-b) for a,b in zip(panels[ref]["scene"],panels[m]["scene"])] for m in ms],lims,xt)
    ax.set_xlabel(L("IoU 差值（百分点）","IoU difference (pp)"))
    legend(ax,[key(0,L("全环","Global"),False),key(1,L("近场","Near field"),False)],2,handlelength=1)


def semantic():
    f,a,b=pair(.078,.443,.618,.98)
    for m,i in zip([sem[0],sem[1],sem[2],sem[5]],[3,1,2,0]):
        a.plot(S,panels[m]["slot"],**style(i))
    a.set(xticks=S,xlim=(.85,5.15),ylim=(47.5,58.5),yticks=np.arange(48,59,2),
          xlabel=L("时隙序号","Slot index"),ylabel=L("全环 IoU (%)","Global IoU (%)"))
    linekey(a,["Full-2D-zlib",L("固定框","Box only"),L("固定凸包","Hull only"),"NoFB-Rel"],[3,1,2,0])
    diff(b,sem[:-1],sem[-1],sem[:-1],(-1.05,5.35),[-1,0,1,2,3,4,5])
    return f


def access():
    f,a,b=pair(.128,.469,.621,.98,top=.832)
    rowaxis(a,ma)
    y=np.arange(len(ma))
    for shift,k,c,h,l in [(-.18,"sent",black,"///",L("空口发送","Transmitted")),
                            (.18,"eff",blue,None,L("有效交付","Delivered"))]:
        a.barh(y+shift,[panels[m][k]/1000 for m in ma],height=.315,
               color=(c if k=="eff" else "white"),hatch=h,edgecolor=c,lw=.7,label=l)
    a.set(xlim=(0,11),xticks=[0,2,4,6,8,10],xlabel=L("每快照比特量 (kbit)","Data per snapshot (kbit)"))
    legend(a,a.get_legend_handles_labels()[0],handlelength=1.4)
    diff(b,ma[:-1],ma[-1],ma[:-1],(-.15,4.7),[0,1,2,3,4])
    return f


def joint37():
    f,a,b=pair(.098,.483,.59,.975,top=.83)
    for x,v in enumerate(scene_diff,1):
        a.bar(x,v,width=.78,color=blue if v>=0 else "white",hatch=None if v>=0 else "///",
              edgecolor=blue if v>=0 else red,lw=.6)
    a.axhline(0,color=black,lw=.75)
    mean=joint["contrasts"]["switch"]["paired"]["u100"]["mean"]
    a.axhline(mean,color=black,ls="--",lw=.85)
    a.text(1,mean+.015,L("均值","Mean")+f" = {mean:.4f}",size=9)
    a.set(xlim=(.1,37.9),xticks=[1,7,13,19,25,31,37],ylim=(-.063,.422),
          xlabel=L("按差值升序排列的场景","Scene rank by increasing difference"),
          ylabel=L("驾驶效用差 Δ(100J)","Utility difference, Δ(100J)"))
    legend(a,[Patch(facecolor=blue,label=L("增益","Gain")),Patch(facecolor="white",edgecolor=red,
           hatch="///",label=L("损失","Loss"))],handlelength=1.45)
    rowaxis(b,[str(i) for i in range(6)])
    for y,(x,z) in enumerate(zip(arms["switch"]["by_seed"],arms["full_nofb"]["by_seed"])):
        p,q=x["u100"],z["u100"]
        b.plot([p,q],[y,y],lw=1,color="#868686")
        b.plot(p,y,**style(1,False))
        b.plot(q,y,**style(0,False))
        b.text((q+p)/2,y-.08,f"+{q-p:.3f}",ha="center",va="bottom",size=8.5,
               bbox=dict(fc="white",ec="none",pad=.3))
    b.set(xlim=(4.865,5.007),xticks=[4.88,4.92,4.96,5],ylabel=L("种子","Seed"),xlabel=L("驾驶效用 100J","Driving utility, 100J"))
    legend(b,[key(1,"Switch",False),key(0,L("完整方案","Full system"),False)],handlelength=1)
    return f


def solvers():
    f,a,b=pair(.092,.464,.609,.978,top=.853)
    p={common:(.51,4.793),math:(15,4.931),heur:(.7,4.933),bc:(1.14,4.999),
       k2:(2.52,4.883),k5:(6.8,5.023)}
    for m,i in zip(methods,[3,2,1,4,3,0]):
        r=sol[m]["orig"]
        xy=(r["p50"],r["U"])
        opts=style(i,False)
        if m==bc: opts.update(ms=4.0)
        if m==k5: opts.update(ms=4.0)
        a.plot(*xy,**opts)
        a.annotate(names[m],xy,xytext=p[m],size=9.2,ha="center",va="center",
                   arrowprops=dict(arrowstyle="-",lw=.65,color=black,shrinkB=2.6))
    a.set_xscale("log")
    a.set(xlim=(.29,31),ylim=(4.727,5.052),xticks=[.3,1,3,10,30],yticks=[4.75,4.8,4.85,4.9,4.95,5],
          xlabel=L("决策时延 P50 (ms)","Median decision latency (ms)"),ylabel=L("驾驶效用 100J","Driving utility, 100J"))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    ms=[common,heur,k2,bc,math]
    forest(b,[names[m] for m in ms],[[ci(u[k5]-u[m])] for m in ms],(-.03,.33),[0,.1,.2,.3])
    b.set_xlabel(L("相对各基线的效用差 Δ(100J)","Utility difference, Δ(100J)"))
    b.text(.978,.065,L("K5r 减基线","K5r minus baseline"),ha="right",transform=b.transAxes,size=9)
    return f


def logticks(ax,which,vals):
    axis=getattr(ax,which+"axis")
    axis.set_major_locator(FixedLocator(vals))
    axis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    axis.set_minor_formatter(NullFormatter())


def latency():
    f,a,b=pair(.084,.464,.595,.978,top=.83)
    # BC nearly coincides with K5r. Its complete numbers appear in Table V.
    ms=[common,heur,k2,k5,math]
    inds=[3,1,4,0,2]
    centerlegend(f,[key(i,names[m]) for m,i in zip(ms,inds)],5)
    for m,i in zip(ms,inds):
        a.plot(range(2,6),np.array(by_n[m])[:,0],**style(i))
        x=times[m]
        assert .12<=x[0]<=x[-1]<=500
        b.step(np.r_[.12,x,500], np.r_[0,np.arange(1,len(x)+1)/len(x),1],
               where="post",markevery=[1+len(x)//2],**style(i))
    a.set_yscale("log")
    a.set(ylim=(.21,400),xticks=[2,3,4,5],xlim=(1.85,5.15),xlabel=L("车辆数","Number of vehicles"),
          ylabel=L("决策时延 P50 (ms)","Median decision latency (ms)"))
    logticks(a,"y",[.3,1,3,10,30,100,300])
    b.set_xscale("log")
    b.set(xlim=(.12,500),ylim=(0,1.035),xlabel=L("单槽决策时延 (ms)","Decision latency per slot (ms)"),
          ylabel=L("经验累积分布","Empirical CDF"))
    logticks(b,"x",[.2,1,5,20,100,500])
    return f


def qos():
    f,a,b=pair(.098,.477,.592,.975,top=.846)
    centerlegend(f,[key(1,L("常规装包","Original packing"),False),key(0,L("末槽保护","Final-slot protection"),False)],2)
    ms=[common,math,heur,bc,k2,k5]
    for ax,metric,lims,ticks,title in [(a,"by_slot",(95.05,100.15),range(96,101),L("关键需求交付率 (%)","Critical delivery (%)")),
                                (b,"car_all",(84,100.5),[85,90,95,100],L("逐车全收率 (%)","All demands met per vehicle (%)"))]:
        rowaxis(ax,[names[m] for m in ms])
        for y,m in enumerate(ms):
            x,z=[sol[m][arm][metric] for arm in ("orig","lexico_s5")]
            if metric=="by_slot":
                x,z=x[-1],z[-1]
            ax.plot([x,z],[y,y],lw=.85,color="#707070")
            ax.plot(x,y,**style(1,False))
            ax.plot(z,y,**style(0,False))
            ax.text((x+z)*.5,y,f"+{z-x:.2f}",ha="center",va="center",size=8.6,
                    bbox=dict(fc="white",ec="none",pad=1.4))
        ax.set(xlim=lims,xticks=list(ticks),xlabel=title)
    return f


def fbl():
    f,a,b=pair(.083,.465,.578,.978,top=.834)
    regimes=["SS","SF","FF"]
    inds=[3,1,0]
    centerlegend(f,[key(i,l) for i,l in zip(inds,regimes)],3)
    # Use markers only on categorical x-axis, not a continuous trend.
    for j,(arm,i) in enumerate(zip(regimes,inds)):
        r=rt["K5r/"+arm]
        nc,tc,np_,tp=r["checks"]
        ys=[100*nc/tc,100*np_/tp,r["air"]["crit_deliv_pct"]]
        a.plot(np.arange(3)+.185*(j-1),ys,**style(i,False))
        b.plot(S,slots["K5r",arm],**style(i))
    a.set(ylim=(24,106),yticks=[30,40,50,60,70,80,90,100],xlim=(-.5,2.5),
          ylabel=L("成功率 (%)","Success rate (%)"))
    a.set_xticks(range(3),[L("公共解码","Common"),L("私有解码","Private"),L("关键交付","Delivery")])
    a.tick_params(axis="x",length=0,pad=6)
    b.set(xlim=(.88,5.12),xticks=S,ylim=(2.65,5.75),xlabel=L("时隙序号","Slot index"),
          ylabel=L("槽末驾驶效用 (×100)",r"Slot utility, $100U_t$"))
    return f


def deadlines():
    f,a,b=pair(.085,.465,.575,.98,top=.83)
    centerlegend(f,[key(i,m) for i,m in zip([3,1,0],["Common","Heur95","K5r"])],3)
    for i,(x,y,z) in zip([3,1,0],curves):
        ix=np.searchsorted(x,[5,10,20],side="right")-1
        for ax,arr in [(a,y),(b,z)]:
            ax.step(x,arr,where="post",lw=1.18,color=pal[i],ls=lines[i])
            ax.plot([5,10,20],arr[ix],**style(i,False))
    a.set_yscale("log")
    logticks(a,"y",[.1,.3,1,3,10,30,100])
    a.set(ylim=(.075,140),ylabel=L("关键需求违约率 (%)","Deadline violation (%)"))
    b.set(ylim=(-.12,5.95),ylabel=L("截止时刻驾驶效用 (×100)",r"Deadline utility, $100J_D$"))
    for ax in [a,b]:
        ax.set(xlim=(0,25),xticks=range(0,26,5),xlabel=L("时延预算 (ms)","Deadline (ms)"))
    return f


def budget():
    f,a,b=pair(.087,.469,.595,.976,top=.83)
    centerlegend(f,[key(i,l) for i,l in zip([3,1,4,0,2],["Common","Heur95","K2r","K5r","Math"])],5)
    for m,i in zip(["Common","heur95","K2r","K5r","RSMA"],[3,1,4,0,2]):
        vs=np.array([r[1:] for r in sh_rows if r[0]==m])
        # Show both overlapping configurations with an outer and inner marker.
        opts=style(i)
        if m=="K2r":
            opts.update(ms=8.3,marker="v",mfc="none",lw=1.55)
        if m=="K5r":
            opts.update(ms=3.3,lw=1.05)
        a.plot(budgets,vs[:,1],**opts)
        b.plot(budgets,vs[:,-1],**opts)
    for ax in (a,b):
        ax.set_xscale("log")
        ax.set(xlim=(4.55,55),xlabel=L("时延预算 (ms)","Deadline (ms)"))
        logticks(ax,"x",budgets)
    a.set(ylim=(-3,105),ylabel=L("按时交付率 (%)","On-time delivery (%)"))
    b.set(ylim=(-.15,5.2),ylabel=L("窗口平均效用 (×100)",r"Time-averaged utility, $100\bar{U}_D$"))
    return f


def training():
    f,a,b=pair(.079,.47,.582,.977,top=.816)
    x=np.arange(1,25)
    for i,j in [(0,0),(1,1)]:
        vals=hist[:,:,j]
        a.plot(x,vals.mean(0),markevery=2,**style(i))
    linekey(a,[L("随机采样","Sampled"),L("贪心参考","Greedy reference")],[0,1])
    counts=hist[:,:,2:].sum(axis=0)
    for i,j in zip([3,1,0],range(3)):
        b.plot(x,100*counts[:,j]/counts.sum(axis=1),markevery=2,**style(i))
    legend(b,[key(i,m) for i,m in zip([3,1,0],["C","P","M"])],3)
    a.set_ylabel(L("训练批次平均效用 100J","Mean training utility, 100J"))
    b.set(ylim=(0,100),ylabel=L("采样动作占比 (%)","Sampled actions (%)"))
    for ax in [a,b]:
        ax.set(xlim=(.55,24.45),xticks=[1,4,8,12,16,20,24],xlabel=L("PPO 更新批次","PPO update batch"))
    return f


def streams():
    f,a,b=pair(.098,.463,.601,.973,top=.836)
    y=np.arange(len(methods))
    for ax in (a,b):
        rowaxis(ax,[names[m] for m in methods])
    den=np.array([5*len(trajectories[m]["orig"]) for m in methods])
    series=[sol[m]["orig"] for m in methods]
    tx,rx=[np.array([r[k] for r in series])*100/den for k in ("dual_tx","dual_rx")]
    private=np.array([r["priv_pct"] for r in series])
    assert np.all(tx>=rx) and np.all(tx<45)
    a.barh(y-.18,tx,.32,color="white",hatch="///",edgecolor=black,lw=.65,label=L("双发","Dual TX"))
    a.barh(y+.18,rx,.32,color=blue,edgecolor=blue,lw=.65,label=L("双收","Dual RX"))
    a.set(xlim=(0,45),xticks=[0,10,20,30,40],xlabel=L("占全部时隙的比例 (%)","Share of all slots (%)"))
    b.barh(y,100-private,.55,color="white",hatch="///",edgecolor=black,lw=.65,label=L("公共流","Common"))
    b.barh(y,private,.55,left=100-private,color=blue,edgecolor=blue,lw=.65,label=L("私有流","Private"))
    for j,v in enumerate(private):
        if v:
            b.text(100-v/2,j,f"{v:.1f}",color="white",ha="center",va="center",size=8.6)
    b.set(xlim=(0,100),xticks=range(0,101,20),xlabel=L("有效交付比特占比 (%)","Share of delivered bits (%)"))
    for ax in (a,b):
        legend(ax,ax.get_legend_handles_labels()[0],handlelength=1.4)
    return f


if __name__=="__main__":
    chosen=[k for k in sys.argv[1:] if k!="--archive"]
    for lang in ("cn","en"):
        dest=OUT/lang
        dest.mkdir(exist_ok=True)
        for idx,fn in enumerate([semantic,access,joint37,solvers,latency,qos,fbl,deadlines,budget,training,streams],1):
            if chosen and str(idx) not in chosen:
                continue
            f=fn()
            base=dest/f"fig{idx:02d}_{stems[idx-1]}"
            f.canvas.draw()
            box=f.get_tightbbox(f.canvas.get_renderer())
            if min(box.x0,box.y0,W-box.x1,H-box.y1)<0:
                raise ValueError((base.name,lang,box.extents))
            for fmt in ("pdf","svg","png"):
                path=base.with_suffix("."+fmt)
                f.savefig(path,dpi=600,facecolor="white")
                if fmt=="svg":
                    lines_svg=path.read_text(encoding="utf-8").splitlines()
                    path.write_text("".join(s.rstrip()+"\n" for s in lines_svg),encoding="utf-8",newline="\n")
            plt.close(f)
            print(lang,idx,flush=True)
