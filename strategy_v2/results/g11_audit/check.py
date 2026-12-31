"""One CPU-only command to reproduce the audit and independently recount CSV outputs."""
import sys
import os
import csv
import json
import subprocess
import hashlib
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
BASE=Path(__file__).resolve().parent
OLD=BASE.parent/"g11"


def read(name):
    return json.loads((BASE/name).read_text("utf8"))


def table(name):
    with (BASE/name).open("r",encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs():
    return {p.name:sha(p) for p in sorted(OLD.iterdir()) if p.is_file()}


def check(ok,description):
    if not ok:
        raise RuntimeError(description)


def main():
    prior=inputs()
    for item in ("mirror","recheck","signals","follow","colors"):
        subprocess.run([sys.executable,"-B",str(BASE/(item+".py"))],check=True,stdout=subprocess.DEVNULL)
    check(prior==inputs(),"Original files changed")
    p=table("pairs.csv")
    report=read("audit.json")
    initial=json.loads((OLD/"report.json").read_text("utf8"))
    keys={(s["board"],s["side"],s["opponent"]) for s in p}
    check(len(p)==len(keys)==960 and len(set(s["board"] for s in p))==96,"Pair count")
    flags=table("pre3s.csv")
    summary=read("follow.json")
    for mode in ("fused","vision"):
        rec=report[mode]
        def win(s,name):
            return int(s[name+"_outcome"]=="win")
        gains=[s for s in p if win(s,mode)>win(s,"ppo")]
        losses=[s for s in p if win(s,mode)<win(s,"ppo")]
        for rows,key,name in ((gains,"late_gain",mode),(losses,"late_loss","ppo")):
            late=[s for s in rows if float(s[name+"_seconds"])>8.]
            check(len(late)==rec[key]["n"],key)
            check(len({s["board"] for s in late})==rec[key]["layouts"],"Layout grouping")
        check(sum(win(s,mode) for s in p)==initial["comparisons"][mode]["wins"],"Outcome count")
        check(sum(int(s[mode+"_risk"]) for s in p)==initial["comparisons"][mode]["risk"],"Risk count")
        check(len(gains)-len(losses)==rec["differ"]["delta"],"Net gains")
        selected=[s for s in flags if s["mode"]==mode]
        check(len(selected)==sum(int(s[mode+"_arm"])==2 for s in p),"Signal coverage")
        for s in selected:
            k=int(s["row"])
            check(s["board"]==p[k]["board"] and int(p[k][mode+"_arm"])==2,"Signal alignment")
        best=next(r for r in table("rules.csv") if r["mode"]==mode and r["rule"]=="other_gap_ge100_no")
        check(int(best["early"])==sum(r["other_gap_ge100"]=="0" for r in selected),"Early decisions")
        check(float(best["wins"])==summary[mode]["summary"]["wins"],"Rule consistency")
        by_color=[s for s in table("colors.csv") if s["mode"]==mode and s["subset"]=="all"]
        check(sum(int(float(s["net"])) for s in by_color)==len(gains)-len(losses),"Color totals")
        print(mode,"verified",len(gains),len(losses))
    print("CPU audit verified. Input files unchanged.")
    result=dict(inputs=prior,files={q.name:sha(q) for q in sorted(BASE.iterdir())
                 if q.name!="manifest.json" and q.suffix in {".py",".json",".csv",".md"}})
    (BASE/"manifest.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
