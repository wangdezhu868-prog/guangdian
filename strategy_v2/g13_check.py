"""Independent CSV vs raw and paired 48-board interval verification after collection."""
import numpy as np
import csv
from strategy_v2.g13_plan import (BASE,LAYOUTS,N,ARMS,BOOT,BOOT_N,FT,SEEDS,RIVALS_,
                                 design,folder,digest,save,read,checked)
from strategy_v2.g13_policy import camera_signals


def direct_trigger(z):
    # Recompute policy from baseline at the fork. No observations from the treatment.
    p=z["proposal"][0]
    alarm=camera_signals(z["local"][0,:,FT],z["tracks"][0,:,FT],z["side"])["both"]
    return (z["active"][0,:,FT]&alarm&(p[:,0]>.5)&(p[:,1]>.5)&(p[:,2]!=11)&(p[:,3]!=11))


def verify(base):
    out=folder(base)
    protocol=design()
    report=read(out/"report.json")
    checked(report["protocol"]==protocol and report["csv"]==digest(out/"pairs.csv"),"Changed results")
    with (out/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    keys=[(r["board"],r["domain"],r["mirror"],r["opponent"],r["side"]) for r in rows]
    checked(len(set(keys))==len(rows)==LAYOUTS*40,"Wrong number of attempts")
    missing=set()
    for suffix in SEEDS:
        raw=out/(suffix+".npz")
        log=read(out/(suffix+".json"))
        checked(log["protocol"]==protocol and log["digest"]==digest(raw),"Batch mismatch")
        with np.load(raw,allow_pickle=False) as f:
            z={key:f[key] for key in ("winner","gold_time","foul_counts","proposal","local","tracks","board",
                     "side","active","override","valid","skills")}
        request=direct_trigger(z)
        checked(np.array_equal(z["override"][2,:,FT]==2,request),"Wrong skill11 timing")
        missing.update(z["board"][~z["valid"].all(0)])
        group=[r for r in rows if r["domain"]+"_"+r["mirror"]==suffix]
        checked(len(group)==N,"Batch record count")
        for j,r in enumerate(group):
            side=("red","white").index(r["side"])
            checked(side==z["side"][j] and int(r["board"])==z["board"][j],"Role or seed")
            checked(r["opponent"]==RIVALS_[j//(2*LAYOUTS)],"Opponent ordering")
            checked(int(r["request"])==int(request[j]),"Wrong request")
            for name,k in [*zip(ARMS,range(3)),("policy",2 if request[j] else 0)]:
                t=float(z["gold_time"][k,j])
                winner=z["winner"][k,j]
                y="win" if winner==side else "loss" if winner>=0 else "both" if t else "unscored"
                checked(r[name+"_result"]==y and abs(float(r[name+"_seconds"])-t)<1.e-6,"Outcome or time")
                checked(int(r[name+"_flag"])==int(z["foul_counts"][k,j,side].any()),"Risk")
    for r in rows:
        checked((r["included"]=="1")== (int(r["board"]) not in missing),"Partial cluster")
    kept=[r for r in rows if r["included"]=="1"]
    table=report["comparisons"]["vs_first"]["all"]
    for i,key in enumerate(("baseline","policy")):
        checked(sum(r[key+"_result"]=="win" for r in kept)==table["wins"][i],"Wins")
        checked(sum(int(r[key+"_flag"]) for r in kept)==table["risk"][i],"Flags")
    gains=np.array([sum(int(r["policy_result"]=="win")-int(r["baseline_result"]=="win")
              for r in kept if int(r["board"])==j)/40. for j in range(BASE,BASE+LAYOUTS) if j not in missing])
    draw=np.random.default_rng(BOOT).integers(0,len(gains),size=(BOOT_N,len(gains)))
    ci=np.percentile(100.*gains[draw].mean(1),[2.5,97.5])
    checked(np.allclose(ci,table["estimate"]["ci"],atol=.000051,rtol=0.),"CI")
    checked(abs(100.*gains.mean()-table["estimate"]["pp"])<=.000051,"Paired mean")
    save(out/"verified.json",dict(protocol=protocol,checked_starts=len(kept),clusters=len(gains),
         raw=len(rows)*3,pp=table["estimate"]["pp"],ci=table["estimate"]["ci"],
         archive={p.name:digest(p) for p in sorted(out.iterdir()) if p.name!="verified.json"
                  and p.suffix in (".json",".npz",".md",".csv")}))
    print("G13 independently verified",base,len(kept),len(gains),table["wins"])
