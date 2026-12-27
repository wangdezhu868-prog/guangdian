"""Recount Mini trials from human-readable paired rows, with layout bootstrap."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

ARMS = ("legacy", "serial", "project", "repeat")
RIVALS = ("ppo","br2","br3","raid")
DOMAINS = ("fixed","noise")


def read(folder,phase):
    protocol=json.loads((folder/"protocol.json").read_text(encoding="utf8"))
    if (tuple(protocol["arms"])!=ARMS or tuple(protocol["roles"])!=RIVALS or
            protocol["candidate"]!=("ppo" if phase=="gold" else "whole294")):
        raise ValueError("unexpected trial")
    data={}
    for j,domain in enumerate(DOMAINS):
        start=protocol["seed"]+j*10000
        with (folder/(domain+".csv")).open(encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                seed,side=int(r["seed"]),int(r["side"])
                arm,role=r["arm"],r["role"]
                if not (r["phase"]==phase and r["domain"]==domain and 0<=seed-start<protocol["layouts"]
                        and side in (0,1) and arm in ARMS and role in RIVALS):
                    raise ValueError("invalid row")
                key=(domain,seed-start,role,side)
                z=data.setdefault(key,{})
                winner,ok,h,risk,same=[int(r[k]) for k in ("winner","valid","health","alerts","same")]
                if (arm in z or winner not in (-1,0,1) or ok!=int(h==0) or same not in (0,1)
                    or risk<0 or (not ok and winner!=-1)):
                    raise ValueError("duplicate or invalid outcome")
                if phase=="whole" and ok:
                    own,rival=int(r["own"]),int(r["rival"])
                    expected=-1 if own==rival else (side if own>rival else 1-side)
                    if expected!=winner:
                        raise ValueError("score mismatch")
                z[arm]=(bool(ok),winner,risk>0,bool(same))
    if len(data)!=len(DOMAINS)*protocol["layouts"]*len(RIVALS)*2 or any(len(z)!=4 for z in data.values()):
        raise ValueError("incomplete trial")
    return protocol,data


def combine(g,r):
    if r is None:
        return g
    # The drawn regular game uses that same arm's new-board gold result.
    return (r[0] and (r[1]!=-1 or g[0]), g[1] if r[1]==-1 else r[1],
            r[2] or (r[1]==-1 and g[2]),r[3] and g[3])


def report(data,n):
    paired=[k for k,d in sorted(data.items()) if all(v[0] for v in d.values())]
    if not paired:
        raise ValueError("no paired starts")
    def totals(keys):
        return {a:dict(wins=sum(data[k][a][1]==k[3] for k in keys),
                       draws=sum(data[k][a][1]<0 for k in keys),
                       alerts=sum(data[k][a][2] for k in keys)) for a in ARMS[:3]}
    out=dict(starts=len(data),paired=len(paired),mismatch=sum(
        not all(u[3] for u in d.values()) or d["serial"]!=d["repeat"] for d in data.values()),
        totals=totals(paired),groups={})
    for column,groups in ((0,DOMAINS),(2,RIVALS),(3,(0,1))):
        for v in groups:
            keys=[k for k in paired if k[column]==v]
            out["groups"][str(v)]=dict(n=len(keys),**totals(keys))
    rng=np.random.default_rng(974338)
    ix=rng.integers(0,n,(2,16384,n))
    for a,b in (("serial","legacy"),("project","serial")):
        sums=np.zeros((2,n,2))
        flips=[0,0]
        for k in paired:
            row=data[k]
            diff=int(row[a][1]==k[3])-int(row[b][1]==k[3])
            sums[DOMAINS.index(k[0]),k[1]]+=[diff,1]
            if diff:
                flips[int(diff>0)]+=1
        r=sums[np.arange(2)[:,None,None],ix].sum((0,2))
        ci=np.quantile(100*r[:,0]/r[:,1],[.0125,.9875])
        out[a+"_vs_"+b]=dict(added=flips[1],lost=flips[0],
            delta_pp=round(100*(flips[1]-flips[0])/len(paired),3),
            ci97_5_pp=ci.round(3).tolist())
    return out


def trials(root):
    gp,g=read(root/"gold","gold")
    rp,r=read(root/"whole","whole")
    if not (gp["seed"]==rp["seed"]+800000 and gp["wheel_limit"]==rp["wheel_limit"]
            and gp["engine"]==rp["engine"] and gp["layouts"]==rp["layouts"]
            and gp["sources"]["strategy_v2/mini_motion.py"]==rp["sources"]["mini_motion.py"]
            and gp["sources"]["hardware_v3/electronics/chassis_link.py"]==rp["sources"]["chassis_link.py"]
            and g.keys()==r.keys()):
        raise ValueError("incompatible trials")
    return gp["layouts"],g,r


def stages(root):
    """Recombine independent gold resets. Keep the same complete cases in every cell."""
    layouts,gold,regular=trials(root)
    keys=[k for k in gold if all(gold[k][a][0] and regular[k][a][0] for a in ARMS)]
    result={}
    for role in ("all",*RIVALS):
        group=[k for k in keys if role=="all" or k[2]==role]
        by_regular={}
        for a in ARMS[:3]:
            direct=sum(regular[k][a][1]==k[3] for k in group)
            ties=[k for k in group if regular[k][a][1]==-1]
            by_regular[a]=dict(regular_wins=direct,ties=len(ties),match_by_gold={
                b:dict(wins=direct+sum(gold[k][b][1]==k[3] for k in ties),
                       draws=sum(gold[k][b][1]==-1 for k in ties))
                for b in ARMS[:3]})
        result[role]=dict(n=len(group),by_regular=by_regular)
    # Fixed regular policy for every gold arm. Resample the same layout
    # clusters as in the original analysis, including direct regular wins.
    hybrid={k:{a:combine(gold[k][a],regular[k]["serial"]) for a in ARMS} for k in keys}
    comparison=report(hybrid,layouts)
    result["all"]["fixed_regular"]=dict(totals=comparison["totals"],
        project_vs_serial=comparison["project_vs_serial"],
        serial_vs_legacy=comparison["serial_vs_legacy"])
    return result


def summarize(root):
    layouts,g,r=trials(root)
    full={k:{a:combine(g[k][a],r[k][a]) for a in ARMS} for k in g}
    files=[root/phase/f for phase in ("gold","whole") for f in ("fixed.csv","noise.csv","protocol.json")]
    return dict(digests={f.relative_to(root).as_posix():sha256(f.read_bytes()).hexdigest() for f in files},
                **{p:report(d,layouts) for p,d in [("gold",g),("regular",r),("match",full)]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--stages",action="store_true",help="cross regular and gold on common starts")
    args=parser.parse_args()
    counts=stages(args.root) if args.stages else summarize(args.root)
    if args.out:
        with args.out.open("x",encoding="utf8") as f:
            json.dump(counts,f,indent=2,allow_nan=False)
            f.write("\n")
    if args.stages:
        print("gold columns:", *ARMS[:3])
        for role,group in counts.items():
            for a,row in group["by_regular"].items():
                print(role,group["n"],a,row["regular_wins"],"wins before",row["ties"],"ties ->",
                      *[v["wins"] for v in row["match_by_gold"].values()])
        print("fixed serial regular",counts["all"]["fixed_regular"])
    else:
        for name in ("gold","regular","match"):
            print(name,{k:v for k,v in counts[name].items() if k!="groups"})
