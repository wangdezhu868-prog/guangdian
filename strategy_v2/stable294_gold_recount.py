"""Independent CSV-only recount for the stable294 + G17 joint trial. Requires NumPy."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np


def load(p):
    return json.loads(p.read_text("utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def recount(root):
    report=load(root/"report.json")
    plan=load(root/"registration.json")
    check(sha(root/"registration.json")==report["protocol"] and sha(root/"pairs.csv")==report["pairs"],"File digest")
    if (root/"SHA256.json").exists():
        for k,h in load(root/"SHA256.json").items():
            check(sha(root/k)==h,"Package file "+k)
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    check(len(rows)==3072,"Incomplete schedule")
    boards={}
    for i,r in enumerate(rows):
        domain=("fixed","noise")[i//1536]
        b=plan["sets"][domain][0]+i//2%96
        side=i%2
        check((r["domain"],r["role"],int(r["board"]),int(r["gold_board"]),r["side"])==
              (domain,plan["roles"][i%1536//192],b,b+800000,("red","white")[side]),"Ordering")
        boards.setdefault(b,[]).append(i)
        check(r["route"] in {"0","20","24"},"Unexpected timing")
        for arm in ("ppo","vision"):
            k=arm+"_"
            valid=int(r[k+"valid"])
            own=int(r[k+"own"])
            rival=int(r[k+"rival"])
            if not valid:
                continue
            check((float(r[k+"time"])>0)==(own+rival>0),"Time/score")
            winner=side if own and not rival else 1-side if rival and not own else -1
            check(winner==int(r[k+"winner"]) and int(winner==side)==int(r[k+"win"]),"Gold winner")
            check(int(r[k+"alert"])==int(int(r[k+"warn"])>0),"Gold warning")
            for plan_name in ("whole","safe_net"):
                p=plan_name+"_"
                if not int(r[p+"valid"]):
                    continue
                lead=int(r[p+"for"])-int(r[p+"against"])
                check(int(lead==0)==int(r[p+"draw"]) and int(lead>0)==int(r[p+"reg"]),"Regular result")
                full=p+k
                check(int(r[full+"win"])==int(lead>0 or (lead==0 and winner==side)),"Full match winner")
                warnings=int(r[p+"warn"])+(int(r[k+"warn"]) if lead==0 else 0)
                check(warnings==int(r[full+"warn"]) and int(r[full+"alert"])==int(warnings>0),"Double-counted risk")
        if r["route"]=="0":
            check(all(r["ppo_"+s]==r["vision_"+s] for s in ("valid","winner","time","own","rival","warn")),"Pass drift")
    check(len(boards)==192 and all(len(x)==16 for x in boards.values()),"Cluster sizes")
    seed,reps=plan["boot"]
    rng=np.random.default_rng(seed)
    # Alternative bootstrap implementation. Gather columns by index, then average across draws.
    pick=np.column_stack([rng.integers(0,96,size=(reps,96)),96+rng.integers(0,96,size=(reps,96))])
    data={k:np.array([int(r[k]) for r in rows]) for k in rows[0] if k not in
          ("domain","role","side","ppo_time","vision_time")}
    ok=(data["ppo_valid"]*data["vision_valid"]).astype(bool)
    checked={}
    for name in ("gold","whole","safe_net","whole_draw","safe_net_draw"):
        context=name.split("_draw")[0]
        prefix="" if context=="gold" else context+"_"
        if not prefix:
            use=ok.copy()
        else:
            use=(data[prefix+"valid"]>0)&((data[prefix+"draw"]==0)|ok)
        if name.endswith("_draw"):
            use&=data[prefix+"draw"]>0
            prefix=""
        q=report["groups"][name]["all"]
        check(int(use.sum())==q["n"],"Eligible starts "+name)
        for outcome,key,ci in (("win","wins","ci"),("alert","alert","alert_ci")):
            a,b=[data[prefix+arm+"_"+outcome] for arm in ("ppo","vision")]
            check([int(a[use].sum()),int(b[use].sum())]==q[key],"Total "+name+outcome)
            per=np.array([[use[v].sum(),((b[v]-a[v])*use[v]).sum()] for v in boards.values()])
            count=per[:,0][pick].sum(1)
            change=per[:,1][pick].sum(1)
            yes=count>0
            if yes.any():
                interval=np.percentile(100.*change[yes]/count[yes],[2.5,97.5])
                check(np.allclose(q[ci],interval,atol=.0000051,rtol=0.),"Cluster CI "+name+outcome)
        checked[name]=dict(n=q["n"],wins=q["wins"],delta=q["delta"],ci=q.get("ci"))
    return checked


if __name__=="__main__":
    print(json.dumps(recount(Path(__file__).resolve().parent),ensure_ascii=False))
