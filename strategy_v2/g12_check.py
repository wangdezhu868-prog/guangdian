"""Independent G12 results recount and publication checks. Uses only CPU."""
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
from strategy_v2.g12_plan import (OUT,ROOT,BASE,LAYOUTS,RIVALS_,BOOT,BOOT_N,ARMS,SEEDS,
                                  checked,read,digest,save,screen,design)


def cases():
    # Strict threshold, late only if no early choice, held and legality veto.
    gap=np.array([99.999,100.,190.,-10.,2.,100.])
    z=dict(adv=np.array([[.1,.12],[.1,.12],[.1,.08],[.08,.4],[.4,.9],[.3,.3]]),
          held=np.zeros((6,2),bool),legal=np.ones((6,2),bool))
    z["held"][4,0]=True
    z["legal"][5,1]=False
    checked(screen(gap,z).tolist()==[2,3,0,3,3,0],"Guard threshold")
    new={k:a.copy() for k,a in z.items()}
    new["adv"][:,1]=-.9
    checked(screen(gap,new)[0]==2,"Late query altered accepted early choice")


def main():
    cases()
    report=read(OUT/"report.json")
    checked(report["design"]==design(),"Different protocol")
    checked(report["data"]["csv"]==digest(OUT/"pairs.csv"),"Edited CSV")
    checked(report["data"]["choices"]==digest(OUT/"choices.npz"),"Mismatched selections")
    checked(read(OUT/"detail.json")["report"]==digest(OUT/"report.json"),"Mismatched detail")
    with (OUT/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    keys=[(r["board"],r["domain"],r["variant"],r["opponent"],r["side"]) for r in rows]
    checked(len(set(keys))==len(rows)==LAYOUTS*40,"Duplicates")
    for code in range(BASE,BASE+LAYOUTS):
        ids=[r for r in rows if int(r["board"])==code]
        checked(len(ids)==40 and len(set(r["included"] for r in ids))==1,"Partial cluster")
    with np.load(OUT/"choices.npz",allow_pickle=False) as z:
        models=("ppo","repeat","vision","fused","vision100","fused100")
        for j,r in enumerate(rows):
            for name in models:
                checked(ARMS[z[name][j]]==r[name+"_arm"],"Arm label")
            for mode in ("vision","fused"):
                early=r[mode+"_arm"]=="race" and float(r["gap_mm"])<100.
                checked((r[mode+"100_arm"]=="race")==early,"Gap rule")
    for suffix in SEEDS:
        path=OUT/(suffix+".npz")
        checked(read(OUT/(suffix+".json"))["digest"]==digest(path),"Raw record")
        with np.load(path,allow_pickle=False) as f:
            direct={k:f[k] for k in ("winner","board","side","gold_time","foul_counts")}
        tag=[r for r in rows if r["domain"]+"_"+r["variant"]==suffix]
        checked(len(tag)==480,"Batch")
        for i,r in enumerate(tag):
            side=("red","white").index(r["side"])
            checked(int(r["board"])==direct["board"][i] and side==direct["side"][i],"Key alignment")
            checked(RIVALS_[i//(2*LAYOUTS)]==r["opponent"],"Opponent")
            for name in models:
                arm=ARMS.index(r[name+"_arm"])
                t=float(direct["gold_time"][arm,i])
                winner=direct["winner"][arm,i]
                expected=("win" if winner==side else "loss" if winner>=0 else "both" if t>0 else "unscored")
                checked(r[name+"_outcome"]==expected and abs(t-float(r[name+"_time"]))<=1.e-6,"Score mapping")
                flag=int((direct["foul_counts"][arm,i,side]>0).any())
                checked(int(r[name+"_risk"])==flag,"Risk mismatch")
    kept=[r for r in rows if r["included"]=="1"]
    for name in models:
        stats=report["comparisons"][name]["all"]
        c=Counter(r[name+"_outcome"] for r in kept)
        checked(stats["outcomes"]==[c[v] for v in ("win","loss","both","unscored")],"CSV totals")
        checked(stats["risk"][1]==sum(int(r[name+"_risk"]) for r in kept),"Flag recount")
        checked(stats["wins"][1]==c["win"],"Win recount")
    # Rebuild primary percentile interval directly from the forty paired games per seed.
    seeds=sorted(set(int(r["board"]) for r in kept))
    effects=np.array([sum(int(r["vision100_outcome"]=="win")-int(r["ppo_outcome"]=="win")
                          for r in kept if int(r["board"])==s)/40. for s in seeds])
    rows0=np.random.default_rng(BOOT).integers(0,len(seeds),size=(BOOT_N,len(seeds)))
    ci=np.percentile(effects[rows0].mean(1)*100.,[2.5,97.5])
    stats=report["comparisons"]["vision100"]["all"]["estimate"]
    checked(np.allclose(ci,stats["ci"],atol=.000051,rtol=0.),"Cluster interval")
    checked(abs(100.*effects.mean()-stats["pp"])<.000051,"Cluster estimate")
    save(OUT/"verified.json",dict(layouts=len(seeds),starts=len(kept),raw_branches=len(rows)*4,
       scripts={p.name:digest(p) for p in sorted(ROOT.glob("g12*.py"))},
       data={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.suffix in (".json",".csv",".npz") and
            p.name not in ("verified.json",)},primary=stats))
    print("Independent CPU recount passed",len(seeds),len(kept),stats["ci"])


if __name__=="__main__":
    main()
