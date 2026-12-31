"""Extract plots from immutable Git blobs. No imports from the simulator."""
from pathlib import Path
from collections import Counter
import csv
import gzip
import json
import subprocess
import hashlib
import sys

import numpy as np
from scipy.stats import t

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
TAG = "thesis-freeze-v1"
DATA = OUT / "data"
DATA.mkdir(exist_ok=True)
sources = {}
REV = "826903fc9c6e21e752eccb89ceaf0a25af97114f"
portable = "--archive" in sys.argv
if portable:
    with (DATA/"sources.csv").open(encoding="utf-8-sig") as f:
        manifest={r["git_path"]:r["sha256"] for r in csv.DictReader(f)}
    STAMP="1798713329"  # freeze timestamp in seconds
else:
    assert subprocess.check_output(["git","rev-parse",TAG+"^{commit}"],cwd=ROOT,text=True).strip() == REV
    STAMP = subprocess.check_output(["git","show","-s","--format=%ct",REV],cwd=ROOT,text=True).strip()


def load(name):
    path = "downlink/audit/" + name
    raw = ((ROOT/path).read_bytes() if portable else
           subprocess.check_output(["git", "show", REV+":"+path], cwd=ROOT))
    sources[path] = hashlib.sha256(raw).hexdigest()
    if portable and sources[path]!=manifest[path]:
        raise ValueError("Data mismatch: "+path)
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def csvfile(name, header, rows):
    with (DATA/(name+".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def same(a, b, tol=1e-9):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def ci(x):
    x = np.array(x)
    n = len(x)
    assert n == 37 and np.isfinite(x).all()
    m = x.mean()
    h = t.ppf(.975, n-1) * x.std(ddof=1) / np.sqrt(n)
    w, l = int(sum(x > 1e-12)), int(sum(x < -1e-12))
    return (m, m-h, m+h, w, n-w-l, l)


ab = load("unified_final37/part_ab_records.json")
c = load("unified_final37/part_c_records.json")
frozen = load("unified_final37/summary.json")
sol = frozen["part_c_summary"]
ids = sorted(frozen["ids"])
cars = {(e["sc"],e["fr"]):len(e["MA"]["RSMA"]["car_mean"]) for e in ab}
assert len(cars) == 185 and Counter(sc for sc,fr in cars) == Counter({sc:5 for sc in ids})
ma = list(ab[0]["MA"])
sem = list(ab[0]["SEM"])
panels, deltas = {}, []
for section, methods in [("SEM",sem),("MA",ma)]:
    for m in methods:
        rs = [e[section][m] for e in ab]
        slot = 100*np.mean([r["slot_mean"] for r in rs], axis=0)
        by_scene = np.array([[100*np.mean([r[v] for a,r in zip(ab,rs) if a["sc"]==sc])
                              for sc in ids] for v in ["overall","near15_mean"]])
        same(slot.mean(),by_scene[0].mean())
        st = {k:sum(r["stats"].get(k,0) for r in rs) for k in ("sent_c","sent_p","eff_c","eff_p")}
        panels[m] = dict(slot=slot, scene=by_scene, iou=by_scene.mean(1),
                         sent=(st["sent_c"]+st["sent_p"])/185,
                         eff=(st["eff_c"]+st["eff_p"])/185, stats=st)
    ref = methods[-1]
    for m in methods[:-1]:
        for i,metric in enumerate(["global_pp","near_pp"]):
            deltas.append([section,ref,m,metric,*ci(panels[ref]["scene"][i]-panels[m]["scene"][i])])
    csvfile("01_semantic" if section=="SEM" else "02_access",
            "method global_pct near_pct slot1 slot2 slot3 slot4 slot5 air_bit_per_snapshot effective_bit_per_snapshot",
            [[m,*panels[m]["iou"],*panels[m]["slot"],panels[m]["sent"],panels[m]["eff"]] for m in methods])
same(panels["RSMA"]["scene"],panels["NoFB-Rel"]["scene"])
same(panels["RSMA"]["iou"],[56.154,59.023],.00051)

common, math, heur, bc, k2, k5 = methods = list(sol)
assert methods == ["Common","RSMA","heur95_K5r","bc_K5r","pair_v2_K2r","pair_v2_K5r"]
names = dict(zip(methods,["Common","Math","Heur95","BC","K2r","K5r"]))
times, by_n, u, qos, latency = {}, {}, {}, {}, []
for m in methods:
    for arm in ("orig","lexico_s5"):
        rs = c[m][arm]
        ref = sol[m][arm]
        assert len(rs)==(1110 if m in (bc,k2,k5) else 185)
        assert {(r['scene'],r['frame']) for r in rs} == set(cars)
        tm = [x for r in rs for x in r["act_ms"]]
        assert min(tm)>0
        same(np.percentile(tm,[50,95]),[ref["p50"],ref["p95"]])
        same(np.mean([r["U"] for r in rs]),ref["U"])
        same(100*np.sum([r["by_slot"] for r in rs],axis=0)/ref["n_req"],ref["by_slot"])
        assert ref["dual_tx"]==sum(r["dual_tx"] for r in rs)
        assert ref["dual_rx"]==sum(r["dual_rx"] for r in rs)
        assert all(r["n_slots"]==5 for r in rs)
        same(ref["priv_pct"],100*sum(r["eff_p"] for r in rs)/sum(r["eff_p"]+r["eff_c"] for r in rs))
        same(ref["car_all"],100*sum(r["car_all"] for r in rs)/sum(r["n_cars_req"] for r in rs))
        assert sum(r["by_slot"][-1] for r in rs)+sum(ref[k] for k in
                ("unsched","lost","part_box","part_hull"))==ref["n_req"]
        z=[]
        for i in ids:
            sr = [r for r in rs if r["scene"]==i]
            z.append((np.mean([r["U"] for r in sr]),
                      100*sum(r["by_slot"][-1] for r in sr)/sum(r["n_req"] for r in sr),
                      100*sum(r["car_all"] for r in sr)/sum(r["n_cars_req"] for r in sr)))
        qos[m,arm] = np.array(z).T
        if arm == "orig":
            u[m]=qos[m,arm][0]
            times[m]=np.sort(tm)
            by_n[m]=[]
            for n in [2,3,4,5]:
                x=[x for r in rs if cars[r["scene"],r["frame"]]==n for x in r["act_ms"]]
                by_n[m].append(np.percentile(x,[50,95]))
                latency.append([m,n,len(x),*by_n[m][-1]])
    for h,metric in enumerate(["100J","delivery_pp","car_all_pp"]):
        deltas.append(["QoS",m+"/lexico_s5",m+"/orig",metric,*ci(qos[m,"lexico_s5"][h]-qos[m,"orig"][h])])
for m in methods[:-1]:
    deltas.append(["solver",k5,m,"100J",*ci(u[k5]-u[m])])
same(ci(u[k5]-u[bc])[:3],[.0123,-.0001,.0248],.000051)
same(by_n[math][-1][0],224.42,.0051)
csvfile("04_solvers","method arm 100J global_pct near_pct dual_tx dual_rx total_slots private_pct p50_ms p95_ms",
        [[m,arm,r["U"],r["glob"],r["near"],r["dual_tx"],r["dual_rx"],5*len(c[m][arm]),r["priv_pct"],r["p50"],r["p95"]]
         for m in methods for arm,r in sol[m].items()])
csvfile("05_latency","method cars active_slots p50_ms p95_ms",latency)
csvfile("05_ecdf","method ms ecdf",([m,x,(i+1)/len(xs)] for m,xs in times.items() for i,x in enumerate(xs)))
csvfile("06_qos","method arm requests slot1_pct slot2_pct slot3_pct slot4_pct slot5_pct car_all_pct unscheduled lost partial_box partial_hull",
        [[m,arm,r["n_req"],*r["by_slot"],r["car_all"],r["unsched"],r["lost"],r["part_box"],r["part_hull"]]
         for m in methods for arm,r in sol[m].items()])
joint=load("joint37/summary.json")
arms=joint["arms"]
for m,stats in joint["contrasts"].items():
    for metric,v in stats["paired"].items():
        row=ci([stats["scenes"][str(i)][metric] for i in ids])
        same(row[:3],[v["mean"],v["lo"],v["hi"]])
        deltas.append(["joint","full_nofb",m,metric,*row])
same(arms["full_nofb"]["overall"]["u100"],sol[k5]["orig"]["U"])
ds=joint["contrasts"]["switch"]["scenes"]
order=sorted(ids,key=lambda i:ds[str(i)]["u100"])
scene_diff=[ds[str(i)]["u100"] for i in order]
csvfile("03_scene","rank scene delta_100J delta_global_pp delta_near_pp delta_delivery_pp",
        [[r,i,*[ds[str(i)][k] for k in ("u100","glob_iou","near_iou","delivery")]] for r,i in enumerate(order,1)])
csvfile("03_joint","method seed 100J global_pct near_pct delivery_pct dual_tx dual_rx private_pct p50_ms p95_ms",
        [[m,i,*[v[k] for k in ("u100","glob_iou","near_iou","delivery","dual_tx","dual_rx","private")],*v["latency"]]
         for m,a in arms.items() for i,v in [("pooled",a["overall"]),*enumerate(a["by_seed"])]])
csvfile("paired37","family reference comparator metric mean lower95 upper95 W T L",deltas)

# Every request stays in the denominator, including never completed requests.
rt=load("urllc_joint_dev6/summary.json")
raw=load("urllc_joint_dev6/raw.json.gz")["episodes"]
assert len(raw)==2520 and len(set(e["sc"] for e,ms in raw))==21 and not set(ids)&{e["sc"] for e,ms in raw}
ff_methods=["Common","heur95","K5r"]
budgets=[5,10,20,50]
curves,slots,air_rows,ff_rows=[],{},[],[]
for m in ff_methods:
    for arm in ["SS","SF","FF"]:
        es=[(e,ms) for e,ms in raw if (e["method"],e["arm"])==(m,arm)]
        ref=rt[m+"/"+arm]
        v=ref["air"]
        slots[m,arm]=np.mean([e["u_by_t"] for e,ms in es],axis=0)
        same(slots[m,arm].mean(),v["u5"])
        a,b,h,l=ref["checks"]
        same(np.sum([e["checks"] for e,ms in es],axis=(0,1)),[a,b,h,l])
        air_rows.append([m,arm,v["u5"],*slots[m,arm],v["delivered"],v["tot_req"],v["crit_deliv_pct"],
                         100*a/b,100*h/l if l else "",v["dual_tx"],v["dual_rx_slots"],v["peff_pct"],*ref["cpu"]])
        if arm!="FF":
            continue
        # Exact empirical staircase, using archived completion timestamps, no fitted curve.
        changes=Counter()
        counts=Counter()
        for e,ms in es:
            fd=Counter(r["first_done_t"] for r in e["req_events"])
            assert len(ms)==3 and e["u_empty"]==0
            for rnd in ms:
                assert len(rnd)==5 and min(rnd)>=0
                prev=e["u_empty"]
                elapsed=0.
                for i,cost in enumerate(rnd):
                    elapsed+=cost+1.
                    changes[elapsed]+=e["u_by_t"][i]-prev
                    counts[elapsed]+=fd[i]
                    prev=e["u_by_t"][i]
        stamps=np.array(sorted(counts))
        vio=100*(1-np.cumsum([counts[x] for x in stamps])/(3*v["tot_req"]))
        utility=np.cumsum([changes[x] for x in stamps])/(3*len(es))
        assert sum(counts.values())==3*v["delivered"] and np.all(vio>0)
        curves.append((np.r_[0,stamps,50],np.r_[100,vio,vio[-1]],np.r_[0,utility,utility[-1]]))
        assert stamps[-1] < 50
        for bgt in budgets:
            records=ref["serial"][str(bgt)]
            i=np.searchsorted(stamps,bgt,side="right")-1
            same([vio[i],utility[i]],np.mean([[r["p_vio_pct"],r["u"]] for r in records],axis=0))
            rates=[r["crit_deliv_pct"] for r in records]
            ff_rows.append([m,bgt,np.mean(rates),min(rates),max(rates),vio[i],utility[i]])
csvfile("07_air","method regime 100J U1 U2 U3 U4 U5 delivered requests delivery_pct common_pass_pct private_pass_pct dual_tx dual_rx private_pct p50_ms p95_ms",air_rows)
csvfile("08_deadlines","method budget_ms delivery_pct min_pct max_pct violation_pct 100JD",ff_rows)
csvfile("08_steps","method ms violation_pct 100JD",([m,*row] for m,cvs in zip(ff_methods,curves) for row in zip(*cvs)))
sh=load("deadline3/metrics.json")["table"]
sh_rows=[]
for m in ["Common","heur95","RSMA","BC","K2r","K5r"]:
    for bgt in budgets:
        v=sh[f"0/{m}/all/{bgt}/1"]
        r=[sh[f"0/{m}/{i}/{bgt}/1"]["crit_deliv_pct"] for i in range(3)]
        same(np.mean(r),v["crit_deliv_pct"])
        sh_rows.append([m,bgt,v["crit_deliv_pct"],min(r),max(r),v["u"],v["area"]])
csvfile("09_shannon","method budget_ms delivery_pct min_pct max_pct 100JD area",sh_rows)
hist=[]
for i in range(6):
    folder="watch12" if not i else ("watch13/" if i<3 else "watch26/")+str(i)
    series=load(f"{folder}/train{i}.json")
    assert [r[0] for r in series]==list(range(24))
    hist.append([[*r,*ns] for k,r,ns in series])
hist=np.array(hist)
csvfile("10_ppo","seed batch sample_100J greedy_100J count_C count_P count_M",
        [[i,j+1,*r] for i,h in enumerate(hist) for j,r in enumerate(h)])
if portable:
    assert sources==manifest
else:
    csvfile("sources","git_path sha256",sorted(sources.items()))
