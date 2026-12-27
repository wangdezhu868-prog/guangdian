"""Post hoc equivalence audit. Keep every pre-registered role in the official aggregates."""
import csv
from pathlib import Path
import numpy as np
from strategy_v2.stable294_gold import OUT,ROOT,VIS,SETS,ROLES,KEYS,load,digest,check,put,prior,SEED


def equal_roles(d,roles,groups,keys,width,arms=False):
    same={}
    for key in keys:
        x=d[key]
        if not arms:
            x=x[None]
        x=x.reshape(len(x),len(roles),width,-1)
        for group in groups:
            v=[roles.index(tag) for tag in group]
            diff=np.any(x[:,v[1:]]!=x[:,v[:1]],axis=-1)
            same.setdefault("/".join(group),{})[key]=int(diff.sum())
    return same


def estimate(rows,cols,key,regular):
    tally={}
    for r in rows:
        k=r["board"]
        if r[key] not in cols:
            continue
        x=tally.setdefault(k,np.zeros(5,np.int64))
        if regular:
            if not int(r["vision_valid"]) or not int(r["ppo_valid"]):
                continue
            x+=np.array([1,int(r["ppo_win"]),int(r["vision_win"]),int(r["ppo_alert"]),int(r["vision_alert"])])
        else:
            if not int(r["included"]):
                continue
            x+=np.array([1,int(r["ppo_event"]=="win"),int(r["vision_event"]=="win"),int(r["ppo_flag"]),int(r["vision_flag"])])
    rng=np.random.default_rng(SEED if regular else 240129)
    clusters=(96,96) if regular else (48,)
    values=np.stack([tally[k] for k in sorted(tally)])
    check(len(values)==sum(clusters),"Alias cluster count")
    draws=0
    begin=0
    for size in clusters:
        ix=rng.integers(0,size,size=(16384,size))
        draws=draws+values[begin:begin+size][ix].sum(1)
        begin+=size
    total=values.sum(0)
    pp=100.*(total[2]-total[1])/total[0]
    ci=np.percentile(100.*(draws[:,2]-draws[:,1])/draws[:,0],[2.5,97.5])
    return dict(roles=list(cols),n=int(total[0]),wins=total[1:3].tolist(),flags=total[3:].tolist(),
                delta=int(total[2]-total[1]),pp=round(float(pp),5),ci=np.round(ci,5).tolist())


def sensitivity(rows):
    return estimate(rows,("buzzer","br3","ppo","br2"),"role",True)


def audit(complete=False):
    # Equivalence is empirical, not an assertion that unrelated future controllers will always be identical.
    old={}
    adapted={}
    g17={}
    aliases=(("buzzer","raid","shadow"),("br2","mirror","defender"))
    stamp=load(VIS/"verified.json")
    for tag in ("main_A","main_B","random_A","random_B"):
        p=VIS/(tag+".npz")
        check(digest(p)==stamp["files"][p.name],"G17 raw digest")
        with np.load(p,allow_pickle=False) as f:
            g17[tag]=equal_roles(f,list(load(VIS/"plan.json")["opponents"]),(("raid","buzzer"),),
                ("score","winner","valid","health","foul_counts","gold_time","cmd","skills","qpos",
                 "settled_q","later_q","later_cmd","later_skill"),96,True)
    for tag in SETS:
        old[tag]=equal_roles(prior(tag),ROLES,aliases,KEYS,192)
    with (VIS/"pairs.csv").open(encoding="utf-8-sig") as file:
        check(digest(VIS/"pairs.csv")==stamp["files"]["pairs.csv"],"G17 summary")
        base=estimate(list(csv.DictReader(file)),("ppo","br2","br3","raid"),"opponent",False)
    out=dict(g17=base,g17_verified=digest(VIS/"verified.json"),g17_differences=g17,
             prior_differences=old,exploratory=True,logic=digest(ROOT/"hysteresis_switcher.py"),source=digest(Path(__file__)))
    if complete:
        proof=load(OUT/"report.json")
        for tag in SETS:
            for arm in ("ppo","vision"):
                path=OUT/(tag+"_"+arm+".npz")
                check(digest(path)==proof["archive"][tag][arm]["raw"],"Joint trial digest")
                with np.load(path,allow_pickle=False) as f:
                    adapted[tag+"_"+arm]=equal_roles(f,ROLES,aliases,(*KEYS,"settled_q","cmd","skill","route","qpos"),192)
        with (OUT/"pairs.csv").open(encoding="utf-8-sig") as file:
            check(digest(OUT/"pairs.csv")==proof["pairs"],"Joint summary")
            out.update(stable=sensitivity(list(csv.DictReader(file))),stable_differences=adapted)
    all_differences=[v for group in (g17,old,adapted) for tag in group.values() for counts in tag.values() for v in counts.values()]
    out["differing_case_fields"]=sum(all_differences)
    put(OUT/("roles.json" if complete else "g17_roles.json"),out)
    return out


if __name__=="__main__":
    import sys
    d=audit("--full" in sys.argv)
    print("G17",d["g17"],"stable",d.get("stable"),"field mismatches",d["differing_case_fields"])
