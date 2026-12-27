"""Static, one-disc table. The G11 comparison is the analytic pre-noise gate only."""
import csv,json
import numpy as np
from hardware_v3.gap100_io.archive import sight
from .matrix import rows,table,ROOT


def compare():
    grid=rows()
    body=np.array([[p["x_forward_mm"],-p["y_left_mm"]] for p in grid])
    ideal=sight(body[None,...],np.array([[1.e7,1.e7]]))[0]
    records=[]
    for p,g in zip(grid,ideal):
        row=dict(case_id=p["case_id"],face=p["face"],station=p["station"],gap_mm=p["gap_mm"],
                 g11_no_miss_unblocked=int(g))
        for rig in ("FR","N45","D54","Q31"):
            for label in ("within","candidate"):row[rig+"_"+label]=0
        records.append(row)
    byid={e["case_id"]:e for e in records}
    with (ROOT/"rays.csv").open(encoding="utf8",newline="") as stream:
        for r in csv.DictReader(stream):
            for key in ("within","candidate"):
                byid[r["case_id"]][r["rig"]+"_"+key]|=int(r[key])
    proof={}
    for g in [None,*sorted(set(e["gap_mm"] for e in records))]:
        sel=[e for e in records if g is None or e["gap_mm"]==g]
        sim=np.array([e["g11_no_miss_unblocked"] for e in sel],bool)
        ref=dict(n=len(sel),sim=int(sim.sum()))
        for name in list(records[0])[5:]:
            seen=np.array([e[name] for e in sel],bool)
            ref[name]=dict(both=int((sim&seen).sum()),sim_only=int((sim&~seen).sum()),
                           jig_only=int((~sim&seen).sum()),neither=int((~sim&~seen).sum()))
        proof[str(g) if g is not None else "all"]=ref
    return records,proof


if __name__=="__main__":
    rec,data=compare()
    table(ROOT/"comparison.csv",rec)
    (ROOT/"comparison.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    for k in ("0","95","99","100","101","105","all"):
        d=data[k]
        print(k,d["sim"],d["Q31_within"],d["Q31_candidate"])
