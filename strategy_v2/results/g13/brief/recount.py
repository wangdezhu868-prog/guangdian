"""Offline G13 package verification. Requires only the Python standard library."""
import csv
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent


def check(ok,text):
    if not ok:
        raise ValueError(text)


def recount():
    files=json.loads((root/"SHA256.json").read_text("utf8"))
    for file,h in files.items():
        check(hashlib.sha256((root/file).read_bytes()).hexdigest()==h,file)
    report=json.loads((root/"summary.json").read_text("utf8"))
    common={}
    for k in ("ppo","vision"):
        rec=report["cohorts"][k]
        with (root/k/"pairs.csv").open("r",encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        keys=[tuple(r[t] for t in ("board","domain","mirror","side","opponent")) for r in rows]
        check(len(keys)==len(set(keys))==1920,"Duplicate or missing start")
        for z,r in zip(keys,rows):
            if r["included"]!="1":
                continue
            expected="spoil" if r["request"]=="1" else "baseline"
            for item in ("result","seconds","flag"):
                check(r["policy_"+item]==r[expected+"_"+item],"Wrong treatment assignment")
            common.setdefault(z,{})[k]=r
        for tag in ("all","main","random","red","white","A","B","main_white","random_white"):
            if tag not in rec["comparisons"]["vs_first"]:
                continue
            use=[r for r in rows if r["included"]=="1" and (tag=="all" or tag in
                    {r["domain"],r["mirror"],r["side"],r["domain"]+"_"+r["side"]})]
            stat=rec["comparisons"]["vs_first"][tag]
            f=rec["funnel"][tag]
            check(len(use)==stat["n"],"Stratum size")
            for label in ("request","warn","both","geometry","feasible"):
                check(sum(int(r[label]) for r in use)==f[label],"Stage "+label)
            check(sum((r["baseline_result"]!="win" and r["policy_result"]=="win") for r in use)==stat["gain"],"Rescues")
            check(sum((r["baseline_result"]=="win" and r["policy_result"]!="win") for r in use)==stat["loss"],"Sacrifices")
            for j,key in enumerate(("baseline","policy")):
                check(sum(r[key+"_result"]=="win" for r in use)==stat["wins"][j],"Wins")
                check(sum(int(r[key+"_flag"]) for r in use)==stat["risk"][j],"Risk")
        print(k,"verified",rec["comparisons"]["vs_first"]["all"]["wins"])
    both=[r for r in common.values() if len(r)==2]
    o=report["cross"]["overlap"]["all"]
    check(len(both)==o["n"],"Paired starts")
    check(sum(r["ppo"]["request"]==r["vision"]["request"]=="1" for r in both)==o["both"],"Both triggered")
    print("Offline recount passed" if not report["test"] else "G12 temporary fixtures only")


if __name__=="__main__":
    recount()
