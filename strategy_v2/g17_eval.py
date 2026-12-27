"""Confirmatory G17 evaluation and application-level replay checks. CPU only."""
import argparse
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from strategy_v2.g17_run import (ROOT,OUT,OLD,N,LAYOUTS,SHAPE,SEED,TAGS,ARMS,RIVALS_,RECORD,END,FT,
    EXTRA,save,digest,read,lock,checked)
from strategy_v2.g12_audit import score_audit,before,transforms
from strategy_v2.g12_report import Score,immutable
from strategy_v2.g11_data import assemble
from strategy_v2.g11_report import decisions
from strategy_v2.g13_policy import VisionPrefix
from strategy_v2.g16_stability import drift,events

RAW=("winner","score","gold_time","gold_mask","health","valid","foul_counts","settled_q","state",
      "active","local","cmd","skills","override","qpos","contact","pressure","tracks",
      "later_q","later_cmd","later_live","later_skill")
CHECK=("active","local","cmd","skills","qpos","tracks","contact","pressure","later_live","later_q",
       "later_cmd","later_skill","settled_q","winner","score","gold_mask","gold_time","foul_counts")


def old_fixture(z,tag):
    """Old G16 trial trajectories only. Duplicate selected vision arm for a disposable fixture."""
    old=decisions(assemble(z,z["valid"].all(0),tag.startswith("random")),"vision")
    j=np.arange(N)
    a=old["action"]
    out=dict(z)
    for k in RAW:
        v=z[k]
        out[k]=np.stack([v[0],v[1],v[a,j],v[a,j]])
    out["prefix"]=np.repeat(z["prefix"][0],4)
    out["order"]=np.array([0,2,3,1] if tag.startswith("main") else [2,0,1,3])
    return out


def batch(tag,dry,protocol):
    src=OLD if dry else OUT
    log=read(src/(tag+".json"))
    engine=read(src/"engine.json")
    seed=31710000 if dry else SEED
    path=src/(tag+".npz")
    checked(log["protocol"]==digest(src/"plan.json")==engine["protocol"],"Raw provenance")
    checked(log["seed"]==seed and log["tag"]==tag and log["digest"]==digest(path),"Archive hash")
    checked(digest(src/"engine.json")==log["engine"] and engine["settings"]==read(OLD/"engine.json")["settings"],"Engine")
    checked(read(src/"geometry.json")==read(OLD/"geometry.json"),"Robot shape")
    if not dry:
        checked(log["protocol"]==protocol,"Wrong run")
    with np.load(path,allow_pickle=False) as f:
        z=dict(f)
    z=old_fixture(z,tag) if dry else z
    checked(z["order"].tolist()==([0,2,3,1] if tag.startswith("main") else [2,0,1,3]),"Execution order")
    checked(z["sizes"].shape==(2,2) and np.allclose(z["sizes"],294.),"Incorrect car")
    checked(z["trackers"].shape==(N,2) and not z["trackers"].any(),"Lidar used")
    before(z,tag)
    checked(np.array_equal(z["board"].reshape(SHAPE),np.broadcast_to(seed+np.arange(LAYOUTS)[None,:,None],SHAPE)),"Bad seeds")
    checked(len(set(z["prefix"]))==1,"No common state")
    checked(np.array_equal(z["valid"],z["health"]==0),"Solver health")
    checked(z["winner"].shape==(4,N) and z["foul_counts"].shape==(4,N,2,3),"Bad outcomes")
    score_audit(z)
    events(z)
    t=z["gold_time"][:,:,None]
    frame=np.arange(RECORD,END+1)*.15
    v=z["valid"].astype(bool)
    checked(np.array_equal(z["active"][v],((t>frame+.0005)|(t==0.))[v]),"Noncausal observations")
    checked(np.isfinite(t).all() and ((t>=0.)&(t<=60.0001)).all(),"Bad times")
    for k,dims in (("local",(28,)),("tracks",(32,6)),("cmd",(2,2)),("skills",(2,)),("qpos",(100,))):
        x=z[k]
        checked(x.shape==(4,N,len(frame),*dims) and np.isfinite(x).all(),"Missing signals "+k)
        stop=FT if k in ("cmd","skills") else FT+1
        checked((x[:,:,:stop]==x[:1,:,:stop]).all(),"Prefix mismatch "+k)
    checked((z["cmd"][:,:,FT,1]==z["cmd"][:1,:,FT,1]).all(),"Contemporaneous rival change")
    checked(not z["override"][:2].any() and (z["state"][:,:,0]==z["state"][:1,:,0]).all(),"Control contamination")
    m={}
    for arm in (2,3):
        # Rebuild each controller from its own history using the G11 batch selector.
        alt={**z}
        for k in RAW:
            alt[k]=z[k][[arm,0,1,5-arm]]
        d=assemble(alt,v.all(0),tag.startswith("random"))
        advice=decisions(d,"vision")
        m[arm]=advice
        expected=np.zeros_like(z["override"][arm])
        prior=np.zeros(N,bool)
        direct=VisionPrefix()
        for j,tick in enumerate((20,24)):
            k=tick-RECORD
            use=slice(k-5,k+1)
            on,skill,adv=direct.advise(tick,z["local"][arm,:,use],z["tracks"][arm,:,use],z["cmd"][arm,:,k-5:k,0],
                 z["side"],z["state"][arm,:,j],z["active"][arm,:,k],prior)
            checked(np.array_equal(on,advice["action"]==j+2),"Not G11 vision")
            checked(np.allclose(adv,advice["adv"][:,j],atol=1.e-7,rtol=0.),"Inconsistent estimate")
            checked(np.array_equal(z["skills"][arm,on,k,0],skill[on]),"Action not executed")
            expected[on,k]=1
            prior|=on
        checked(np.array_equal(expected,z["override"][arm]),"Unexpected action")
    return z,m,log


def stability(z,left,right):
    q={k:z[k][[left,right]] for k in CHECK}
    q["board"]=z["board"]
    raw=drift(q)
    return {k:raw[k] for k in ("physical_bits","recorded_bits","cmd","qpos","settled_q","winner","gold_time",
        "foul_counts","score","skills","tracks","local","pressure","pressure_abs","car_mm","disc_mm")}


def gather(dry,protocol):
    parts=[]
    snapshots={}
    proof={}
    for tag in TAGS:
        z,advice,m=batch(tag,dry,protocol)
        snapshots[tag]={k:z[k] for k in ("q0","colors","values","params","delay")}
        proof[tag]=m
        i=np.arange(N)
        w,r=events(z)
        row={k:z[k] for k in ("board","domain","orientation","side","opponent","delay")}
        row.update(keep=z["valid"].all(0),win=w.astype(float),risk=r.astype(float),time=z["gold_time"].T,
          pending=(z["winner"].T<0).astype(float),action=advice[2]["action"],action2=advice[3]["action"],
          adv=advice[2]["adv"],fast=advice[2]["fast"],held=advice[2]["held"],legal=advice[2]["legal"])
        j=FT+4*(row["action"]==3)
        row["changed"]=(row["action"]!=0)&(np.linalg.norm(z["cmd"][2,i,j,0]-z["cmd"][0,i,j,0],axis=1)>.05)
        for label,a,b in (("ppo",0,1),("vision",2,3),("pass",0,2)):
            row.update({label+"_"+k:v for k,v in stability(z,a,b).items()})
        parts.append(row)
    transforms(snapshots)
    d={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    b=d["board"]
    checked(len(set(b))==LAYOUTS and np.all(np.bincount(b-b.min())==40),"Cluster mismatch")
    d["keep"]=~np.isin(b,b[~d["keep"]])
    checked(d["keep"].any(),"No intact layouts")
    return d,proof


def summarize(d):
    s=Score(d)
    s.groups["strong"]=np.isin(d["opponent"],[3,4])
    result={}
    for name,left,right in (("primary",0,2),("repeat",1,3)):
        first=s.compare(np.full(len(s.i),right),np.full(len(s.i),left))
        act=d["action" if right==2 else "action2"]
        for label,row in first.items():
            k=s.keep&s.groups[label]
            row.update(requests=int((k&(act>0)).sum()),early=int((k&(act==2)).sum()),late=int((k&(act==3)).sum()))
            row.pop("changed")
        result[name]=first
    main=result["primary"]
    replay={}
    for label in ("ppo","vision","pass"):
        k=s.keep&((d["action"]==0) if label=="pass" else True)
        sub={key[len(label)+1:]:val[k] for key,val in d.items() if key.startswith(label+"_")}
        replay[label]=dict(n=int(k.sum()),**{f:(float(v.max()) if len(v) else 0.) if f in ("pressure_abs","car_mm","disc_mm") else int(v.sum()) for f,v in sub.items()})
    phases={}
    for k,label in ((0,"pass"),(2,"early"),(3,"late")):
        use=d["keep"]&(d["action"]==k)
        w=d["win"][use,2]-d["win"][use,0]
        phases[label]=dict(n=len(w),changed=int(d["changed"][use].sum()),gain=int((w>0).sum()),loss=int((w<0).sum()),
           risk=int((d["risk"][use,2]-d["risk"][use,0]).sum()))
    q=main["all"]
    consistency=all(all(r[key]==0 for key in ("physical_bits","winner","score","gold_time","foul_counts")) for r in replay.values())
    take=dict(all_layouts=q["estimate"]["layouts"]==LAYOUTS,positive_interval=q["estimate"]["ci"][0]>0.,
         signs=all(main[k]["estimate"]["delta"]>0 for k in ("main","random","red","white","A","B","strong")),
         flags=q["risk"][1]<=q["risk"][0],same_interventions=not bool((s.keep&(d["action"]!=d["action2"])).any()),
         stable=consistency)
    return dict(**result,phases=phases,stability=replay,criteria=take,eligible_for_review=all(take.values()))


def csv_bytes(d):
    buf=io.StringIO(newline="")
    for i,b in enumerate(d["board"]):
        row=dict(board=b,domain=("main","random")[d["domain"][i]],variant="AB"[d["orientation"][i]],
            side=("red","white")[d["side"][i]],opponent=RIVALS_[d["opponent"][i]],included=int(d["keep"][i]),
            delay=int(d["delay"][i]),route=int(d["action"][i]),route_repeat=int(d["action2"][i]),motion=int(d["changed"][i]))
        for j,t in enumerate((20,24)):
            for k in ("adv","fast","held","legal"):
                row[k+str(t)]="" if j and d["action"][i]==2 else float(d[k][i,j])
        for j,k in enumerate(ARMS):
            row[k+"_event"]="win" if d["win"][i,j] else ("both" if d["time"][i,j] else "unscored") if d["pending"][i,j] else "loss"
            row[k+"_time"]=float(d["time"][i,j])
            row[k+"_flag"]=int(d["risk"][i,j])
        for k in ("ppo","vision","pass"):
            row[k+"_bits"]=int(d[k+"_physical_bits"][i])
        if i==0:
            writer=csv.DictWriter(buf,fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


def evaluate(target,dry,protocol):
    from strategy_v2.g17_check import check,report
    d,proof=gather(dry,protocol)
    r=summarize(d)
    immutable(target/"pairs.csv",csv_bytes(d))
    r.update(protocol=protocol,fixture=dry,manifests=proof,csv=digest(target/"pairs.csv"))
    save(target/"report.json",r)
    confirm=check(target,dry)
    if dry:
        q=r["primary"]["all"]
        checked(q["wins"]==[924,981] and q["early"]==328 and q["late"]==23,"G16 reproduction")
        save(OUT/"preflight.json",dict(protocol=protocol,prior="G16 historical trajectories with duplicated vision for format tests, not a new trial.",
            proof=confirm,vision=q["wins"],early=q["early"],late=q["late"]))
    else:
        immutable(OUT/"report.md",report(r))
        names=["report.json","report.md","pairs.csv","plan.json","preflight.json","geometry.json","engine.json"]
        names.extend(tag+ext for tag in TAGS for ext in (".npz",".json"))
        save(OUT/"verified.json",dict(protocol=protocol,proof=confirm,files={f:digest(OUT/f) for f in names}))
    print("G16 fixture" if dry else "G17",confirm,r["criteria"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    dry=p.parse_args().prepare
    protocol=lock()
    with TemporaryDirectory() as tmp:
        evaluate(Path(tmp) if dry else OUT,dry,protocol)
