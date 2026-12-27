"""Standalone CSV-level G18 paired audit. Only Python and NumPy are needed."""
from pathlib import Path
import csv
from hashlib import sha256
import json
import numpy as np


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def verify(root):
    get=lambda k:json.loads((root/k).read_text("utf8"))
    digest=lambda k:sha256((root/k).read_bytes()).hexdigest()
    if (root/"SHA256.json").exists():
        for k,h in get("SHA256.json").items():
            check(digest(k)==h,k)
    spec=get("plan.json")
    q=get("report.json")
    check(q["protocol"]==digest("plan.json") and q["rows"]==digest("pairs.csv"),"Provenance")
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    records={}
    check(len(rows)==1536 and spec["roles"]==["ppo","br2","br3","raid"],"Distinct roles")
    for i,r in enumerate(rows):
        tag=("fixed","noise")[i//768]
        side=i%2
        board=spec["sets"][tag]+(i//2)%96
        role=spec["roles"][i//192%4]
        check((r["domain"],int(r["board"]),int(r["side"]),r["role"])==(tag,board,side,role),"Paired keys")
        seen=int(r["offered"])
        took=int(r["taken"])
        check(seen in (0,20,24) and took in (0,seen),"Bad timing")
        if seen:
            v=float(r["predicted_delta"])-.75*max(0.,float(r["predicted_risk"]))
            if abs(v)>2.e-7:
                check(bool(took)==(v>0.),"Wrong decision")
        else:
            check(not r["predicted_delta"] and not r["predicted_risk"],"Unsupported prediction")
        good=int(r["ppo_valid"]) and int(r["g18_valid"])
        item=np.array([1,0,0,0,0],int)
        for j,name in enumerate(("ppo","g18")):
            w=int(r[name+"_winner"])
            won=int(r[name+"_wins"])
            check(won==int(w==side),"Winner")
            item[1+j]=won
            item[3+j]=int(r[name+"_flags"])
        if not took:
            check(item[1]==item[2] and item[3]==item[4],"Pass discrepancy")
        records.setdefault(board,[]).append(item*good)
    check(len(records)==192 and all(len(x)==8 for x in records.values()),"Board balance")
    totals=np.stack([np.sum(r,axis=0) for r in records.values()])
    rng=np.random.default_rng(spec["inference"]["seed"])
    samples=0
    for array in np.split(totals,2):
        ids=rng.integers(0,96,size=(spec["inference"]["draws"],96))
        counts=np.zeros((len(ids),96),np.float32)
        np.add.at(counts,(np.arange(len(ids))[:,None],ids),1)
        samples=samples+counts@array.astype(np.float32)
    all_=q["groups"]["all"]
    result={}
    for key,j in (("wins",1),("flags",3)):
        ref=all_[key]
        check(ref["totals"]==totals.sum(0)[j:j+2].tolist(),"Outcome")
        use=samples[:,0]>0
        delta=samples[use,j+1].astype(float)-samples[use,j]
        ci=np.percentile(100.*delta/samples[use,0],[2.5,97.5])
        check(np.max(np.abs(np.asarray(ref["ci"])-ci))<.00000051,"Cluster interval")
        result[key]=dict(totals=ref["totals"],ci=ci.tolist())
    for key,group in q["groups"].items():
        valid=[r for r in rows if int(r["ppo_valid"]) and int(r["g18_valid"]) and
               key in ("all",r["domain"],("red","white")[int(r["side"])],r["role"])]
        check(len(valid)==group["n"],"Stratum size")
        for k in ("wins","flags"):
            check(group[k]["totals"]==[sum(int(r[a+"_"+k]) for r in valid) for a in ("ppo","g18")],"Stratum stats")
    return result


if __name__=="__main__":
    print(verify(Path(__file__).resolve().parent))
