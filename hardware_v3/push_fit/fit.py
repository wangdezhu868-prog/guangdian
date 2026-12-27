"""Read a coast_io corner recording or a manifest; fit the panel contact grid on CPU."""
import argparse,hashlib,csv
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from .track import setup,describe,read,write,project,check,CASES,SLOPES
from .simulate import scores,GRID


def analyze(c,case_id,t,body,disc,meta):
    row=CASES[case_id]
    out=describe(c,row,t,body,disc)
    out.update(source=c["source"],case_id=case_id,split=row["split"],quality=meta)
    return out

def coverage(rows):
    # Pass at every repeated trial from the 72 mm reference to the indicated station.
    # Sparse sampled offsets, not a continuous physical edge or a confidence interval.
    groups=defaultdict(list)
    for x in rows:groups[x["case_id"]].append(x)
    report={}
    for key in SLOPES:
        for edge in "LR":
            good=[];first_no=None;unresolved=[];station=[]
            for t in (72,132,145,150,154,158):
                group=groups[key[-1]+edge+f"{t:03d}"]
                status=Counter(d["passes_200"] for d in group)
                decision="unresolved"
                if len(group)>=3:
                    if status["yes"]==len(group):decision="all_pass"
                    if status["no"]==len(group):decision="all_fail"
                if decision=="all_pass" and first_no is None and not unresolved:good.append(t)
                if decision=="all_fail" and first_no is None:first_no=t
                if decision=="unresolved":unresolved.append(t)
                intervals=[(abs(d["aim_mm"])-d["aim_bound_mm"],abs(d["aim_mm"])+d["aim_bound_mm"]) for d in group]
                station.append(dict(t_mm=t,observations=len(group),counts=dict(status),state=decision,
                     actual_t_range_mm=[min(a for a,b in intervals),max(b for a,b in intervals)] if group else None))
            report[key+"_"+edge]=dict(last_contiguous_nominal_station_mm=good[-1] if good else None,
                   first_all_failed_nominal_station_mm=first_no,unresolved=unresolved,stations=station)
    return report

def fit(c,recordings):
    setup(c)
    runs=set();fingerprints=set();rows=[];train=[];test=[]
    for run_id,case_id,t,body,disc,meta in recordings:
        check(run_id and run_id not in runs and meta["raw_sha256"] not in fingerprints,"duplicate recording")
        runs.add(run_id);fingerprints.add(meta["raw_sha256"])
        row=analyze(c,case_id,t,body,disc,meta)
        row["run_id"]=run_id;rows.append(row)
        target=train if row["split"]=="fit" else test
        target.append((case_id,t,body,disc))
    check(len(train)>=6 and len(test)>=2,"insufficient independent passes")
    # Fix weights per station, not per frame or repeat count.
    names=sorted({r[0] for r in train})
    check(len(names)>=6 and set(CASES[k]["guide"] for k in names)==set(SLOPES) and
          set(CASES[k]["edge"] for k in names)=={"L","R"},"need both edges and all guides")
    floors=[c["floor_mu"]+i*c["floor_error"] for i in (0,-1,1)]
    def score(data,mu,f):
        result=defaultdict(list)
        for case,t,b,p in data:
            m=scores(c,t,b,p,f,mu)
            result[case].append(m)
        s=np.mean([np.mean(v,axis=0) for v in result.values()],axis=0)
        return dict(loss_mm=float(s[0]),moving_mae_mm=float(s[1]),rest_mae_mm=float(s[2]),
                      cases=len(result),passes=len(data))
    sweeps=[]
    for floor in floors:
        trial=[dict(mu=mu,**score(train,mu,floor)) for mu in GRID]
        best=min(trial,key=lambda r:r["loss_mm"])
        # Conservative score ties under pose uncertainty; no claim of a statistical interval.
        band=2*(c["puck_bound_mm"]+c["tag_bound_mm"]+c["assembly_bound_mm"])
        sweeps.append(dict(floor=floor,best=best["mu"],grid=trial,loss_tie_mm=band,
                           competing=[r["mu"] for r in trial if r["loss_mm"]<=best["loss_mm"]+band]))
    nominal=sweeps[0]["best"]
    ties=sorted(set(k for row in sweeps for k in row["competing"]))
    complete=all(Counter(d["case_id"] for d in rows)[k]>=3 for k in CASES)
    reasons=[]
    if len(ties)>1:reasons.append("non_unique_at_error_budget")
    if nominal in (GRID[0],GRID[-1]):reasons.append("grid_endpoint")
    if not complete:reasons.append("incomplete_matrix")
    if max(v["aim_bound_mm"] for v in rows)>=2.:reasons.append("adjacent_stations_may_overlap")
    if c["source"]!="pi":reasons.append("synthetic_only")
    if len(names)<len([a for a in CASES.values() if a["split"]=="fit"]):reasons.append("sparse_train")
    # Never use holdout movement to pick a coefficient.
    blind=score(test,nominal,floors[0])
    base=score(test,.45,floors[0])
    return dict(source=c["source"],batch=c["batch"],terrain=c["surface"],piece=c["piece"],
        face=c["front_face"],parameters=c,nominal_fit_candidate=nominal,possible_grid_values=ties,train=sweeps,
        holdout=dict(selected=blind,existing_point45=base),not_resolved=reasons,
        sampled_width=coverage(rows),passes=rows)

def record(c,run,case,corners,lens):
    log=read(corners)
    t,b,d,meta=project(log,read(lens),c,run)
    meta.update(raw_sha256=log["raw_sha256"],corner_sha256=hashlib.sha256(corners.read_bytes()).hexdigest())
    check(len(meta["raw_sha256"])==64,"raw digest")
    return run,case,t,b,d,meta

def load(c,path):
    with path.open("r",encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            check(all(row.get(k,"").strip() for k in ("run_id","case_id","corners","lens")),"manifest")
            yield record(c,row["run_id"],row["case_id"],path.parent/row["corners"],path.parent/row["lens"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("settings",type=Path);p.add_argument("manifest",type=Path)
    p.add_argument("--single",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    c=setup(read(args.settings))
    data=list(load(c,args.manifest))
    if args.single:
        check(len(data)==1,"one recording only")
        run,*case=data[0]
        report=analyze(c,*case);report.update(run_id=run)
    else:report=fit(c,data)
    write(args.out,report)
    print(report["source"],"saved",args.out)

if __name__=="__main__":main()
