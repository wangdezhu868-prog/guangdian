"""Independent spreadsheet-level recount of full-match outcomes using Python and NumPy only."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import numpy as np


def check(ok,why):
    if not ok:
        raise ValueError(why)


def recount(root):
    get=lambda name:json.loads((root/name).read_text("utf8"))
    sha=lambda name:sha256((root/name).read_bytes()).hexdigest()
    if (root/"SHA256.json").exists():
        for k,h in get("SHA256.json").items():
            check(sha(k)==h,k)
    s=get("report.json")
    spec=get("plan.json")
    check(sha("plan.json")==s["protocol"] and sha("pairs.csv")==s["csv"],"Digests")
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    check(len(rows)==3072,"Denominator")
    v={k:np.asarray([float(r[k]) for r in rows]) for k in rows[0]}
    i=np.arange(3072)
    board=38100000+i//1536*10000+(i//2)%96
    for k,x in (("board",board),("gold_board",board+800000),("noise",i//1536),("role",(i%1536)//192),("side",i%2)):
        check(np.array_equal(v[k],x),"Key "+k)
    for arm in ("ppo","g18"):
        name=arm+"_"
        ours=v[name+"own"]>0
        theirs=v[name+"rival"]>0
        winner=np.where(ours^theirs,np.where(ours,v["side"],1-v["side"]),-1)
        check(np.array_equal(winner,v[name+"winner"]),"First scorer")
        check(np.array_equal(v[name+"time"]>0,ours|theirs),"Time")
        check(np.array_equal(v[name+"win"],ours&~theirs),"Pure win")
        for plan in ("whole","mean_gate","fused"):
            p=plan+"_"
            ok=v[p+"valid"]>0
            ahead=v[p+"own"]>v[p+"rival"]
            tied=v[p+"own"]==v[p+"rival"]
            win=ahead|(tied&ours&~theirs)
            warnings=v[p+"warn"]+tied*v[name+"warn"]
            for col,expected in (("win",win),("alert",warnings>0),("warn",warnings)):
                check(np.array_equal(expected[ok],v[p+name+col][ok]),"Full-match "+col)
            check(np.array_equal(tied&ok,v[p+"draw"]),"Draw")
    passed=v["route"]==0
    check(((v["route"]==v["offered"])|passed).all(),"Timing")
    for col in ("time","winner","warn","own","rival"):
        check(np.array_equal(v["ppo_"+col][passed],v["g18_"+col][passed]),"Pass mismatch")
    seed,reps=spec["bootstrap"]
    rand=np.random.default_rng(seed)
    indices=np.column_stack([rand.integers(0,96,size=(reps,96)),rand.integers(96,192,size=(reps,96))])
    boards=np.unique(board)
    out={}
    for plan,label in zip(("whole","mean_gate","fused"),("primary","secondary","exploratory")):
        good=(v["whole_valid"]>0)&(v[plan+"_valid"]>0)
        g=s["comparisons"][label]
        for key,group in g.items():
            mask={"all":np.ones(len(i),bool),"common":(v["whole_valid"]*v["mean_gate_valid"]*v["fused_valid"])>0,
                "all_ten":v["all_valid"]>0,"fixed":v["noise"]==0,"noise":v["noise"]==1,"red":v["side"]==0,
                "white":v["side"]==1,**{role:v["role"]==j for j,role in enumerate(spec["roles"])}}[key]
            k=good&mask
            check(int(k.sum())==group["n"],"Valid starts")
            step0=v["whole_ppo_win"]
            step1=v[plan+"_ppo_win"]
            step2=v[plan+"_g18_win"]
            check(int((step1-step0)[k].sum())==group["reg_only"] and int((step2-step1)[k].sum())==group["gold_only"],"Contributions")
            for target in ("win","alert"):
                a=v["whole_ppo_"+target]
                b=v[plan+"_g18_"+target]
                check([int(a[k].sum()),int(b[k].sum())]==group[target]["totals"],"Totals")
                if key!="all":
                    continue
                by=np.array([[k[board==p].sum(),((b-a)*k)[board==p].sum()] for p in boards])
                n=by[:,0][indices].sum(1)
                delta=by[:,1][indices].sum(1)
                ci=np.percentile(100.*delta/n,[2.5,97.5])
                check(np.max(abs(np.array(group[target]["ci"])-ci))<.00000051,"Paired interval")
        out[label]=dict(n=g["all"]["n"],wins=g["all"]["win"]["totals"],ci=g["all"]["win"]["ci"])
    return out


if __name__=="__main__":
    print(recount(Path(__file__).resolve().parent))
