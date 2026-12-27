"""Recount first-goal outcomes, all arm assignments and primary interval from raw files."""
from collections import Counter
import csv
import numpy as np
from strategy_v2.g15_plan import (OUT,G12,SEEDS,BASE,OLD_BASE,N,LAYOUTS,BOOT,BOOT_N,RIVALS_,ARMS,NAMES,
                                  read,digest,checked,save,lock)


def verify(root,dry,protocol):
    source=G12 if dry else OUT
    seed=OLD_BASE if dry else BASE
    report=read(root/"report.json")
    checked(report["fixture"]==dry and report["protocol"]==protocol,"Different report")
    for k,file in (("csv","pairs.csv"),("choices","choices.npz")):
        checked(report["files"][k]==digest(root/file),"Changed "+file)
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    keys={tuple(r[k] for k in ("board","domain","variant","side","opponent")) for r in rows}
    checked(len(keys)==len(rows)==LAYOUTS*40,"Duplicate or missing pair")
    p=read(OUT/"fit.json")["selected"]["cutoff"]
    e=read(OUT/"extra.json")["selected"]["cutoff"]
    with np.load(root/"choices.npz",allow_pickle=False) as z:
        for j,r in enumerate(rows):
            early=bool(int(r["proposed"]))
            cont="late" if int(r["late"]) else "ppo"
            expected=dict(ppo="ppo",repeat="repeat",vision="race" if early else cont,
                keep="race" if early and float(r["keep_score"])>p else cont,
                extra="race" if int(r["eligible"]) and float(r["extra_score"])>e else cont)
            for name in NAMES:
                checked(ARMS[z[name][j]]==r[name+"_arm"]==expected[name],"Chosen action")
    invalid=set()
    archive={}
    for tag in SEEDS:
        logfile=source/(tag+".json")
        m=read(logfile)
        raw=source/(tag+".npz")
        checked(digest(raw)==m["digest"] and m==report["proof"]["batches"][tag]["manifest"],"Archive changed")
        archive[tag]=digest(logfile)
        with np.load(raw,allow_pickle=False) as f:
            z={k:f[k] for k in ("winner","foul_counts","gold_time","board","side","override","valid")}
        invalid.update(z["board"][~z["valid"].all(0)])
        use=[r for r in rows if r["domain"]+"_"+r["variant"]==tag]
        checked(len(use)==N,"Bad batch")
        for j,r in enumerate(use):
            s=("red","white").index(r["side"])
            checked(s==z["side"][j] and int(r["board"])==z["board"][j],"Key mismatch")
            checked(RIVALS_[j//(2*LAYOUTS)]==r["opponent"],"Opponent mismatch")
            for k in NAMES:
                arm=ARMS.index(r[k+"_arm"])
                if arm>=2:
                    checked(z["override"][arm,j,8+4*(arm-2)]==1,"Unexecuted intervention")
                t=float(z["gold_time"][arm,j])
                w=z["winner"][arm,j]
                event="win" if w==s else "loss" if w>=0 else "both" if t else "unscored"
                checked(r[k+"_outcome"]==event and abs(float(r[k+"_seconds"])-t)<1.e-6,"Event mismatch")
                checked(int(r[k+"_flag"])==int(z["foul_counts"][arm,j,s].any()),"Wrong flag")
    for j in range(seed,seed+LAYOUTS):
        batch=[r for r in rows if int(r["board"])==j]
        checked(len(batch)==40 and all((r["included"]=="1")== (j not in invalid) for r in batch),"Partial cluster")
    use=[r for r in rows if r["included"]=="1"]
    for name in NAMES:
        stat=report["comparisons"][name]["all"]
        c=Counter(r[name+"_outcome"] for r in use)
        checked([c[k] for k in ("win","loss","both","unscored")]==stat["outcomes"],"Outcome totals")
        checked(c["win"]==stat["wins"][1] and sum(int(r[name+"_flag"]) for r in use)==stat["risk"][1],"Totals")
    layouts=sorted(set(int(r["board"]) for r in use))
    draw=np.random.default_rng(BOOT).integers(0,len(layouts),size=(BOOT_N,len(layouts)))
    for name,reference in (("keep","vision"),("keep","ppo"),("extra","vision"),("extra","ppo"),("vision","ppo")):
        table=report["comparisons"][name if reference=="ppo" else name+"_vs_vision"]["all"]
        written=table["estimate"]
        effects=np.array([sum(int(r[name+"_outcome"]=="win")-int(r[reference+"_outcome"]=="win")
                        for r in use if int(r["board"])==board)/40. for board in layouts])
        ci=np.percentile(effects[draw].mean(1)*100.,[2.5,97.5])
        checked(np.allclose(ci,written["ci"],atol=.000051,rtol=0.) and abs(written["pp"]-100.*effects.mean())<.000051,"Cluster interval")
        checked(sum(r[name+"_arm"]!=r[reference+"_arm"] for r in use)==table["changed"],"Change count")
    return dict(layouts=len(layouts),starts=len(use),branches=4*len(rows),archive=archive,fixture=dry)


if __name__=="__main__":
    protocol=lock()
    proof=verify(OUT,False,protocol)
    save(OUT/"verified.json",dict(protocol=protocol,proof=proof,files={f:digest(OUT/f) for f in
                ("geometry.json","preflight.json","report.json","report.md","pairs.csv","choices.npz")}))
    print("Independent G15 recount:",proof)
