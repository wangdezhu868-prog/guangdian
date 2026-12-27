"""Post-hoc G19 opponent classification audit. No motors, training or new matches.
python -B -m strategy_v2.g20_audit          # rebuild from verified raw archives, using Warp CPU
python -B -m strategy_v2.g20_audit --check  # recompute all summaries from portable NumPy evidence
"""
import argparse
import csv
import hashlib
from io import StringIO,BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import os
import numpy as np


ROOT=Path(__file__).resolve().parent
G=ROOT/"results/g19"
OUT=ROOT/"results/g20_audit"
ROLES=("ppo","br2","br3","raid")
PAIRED="38d975817656beb1509ab85b4c382527240ee8bf5a7378ea129334e54bc14a22"
HOLD="2c8779b3b1cdd52f97dfc048664377d8f3cb80625621c31371aec6250b446ff0"
PLAN="6f19cf83b6143bded3d22e7bbdac6428a40f0808fd280369e3acca446b6dedae"
STEPS=33
FORK=24


def require(a,why):
    if not a:
        raise RuntimeError(why)


def read(p):
    return json.loads(p.read_text("utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(file,b):
    if file.exists():
        require(file.read_bytes()==b,"Existing evidence changed "+str(file))
    else:
        with file.open("xb") as f:
            f.write(b)


def archive():
    require(sha(G/"paired.json")==PAIRED and sha(G/"holdout.json")==HOLD and sha(G/"protocol.json")==PLAN,"G19 seals")
    params=read(G.parent/"g18/plan.json")
    require(read(G/"protocol.json")["parent"]==sha(G.parent/"g18/plan.json"),"Prior model")
    for path,digest in params["ppo_sources"].items():
        require(sha(ROOT.parent/path)==digest,"Archived source "+path)
    for name in ("skills","mini_kernels","mini_geometry","belief","opponent_model","obs_builder","hysteresis_switcher"):
        require(sha(ROOT/(name+".py"))==params["source"][name],"Rules "+name)
    records=[]
    hashes={}
    for dataset in ("test","fit"):
        for domain in ("fixed","noise"):
            folder=G/dataset/domain
            test=dataset=="test"
            if test:
                m=read(folder/"results.json")
                require(m["data"]==sha(folder/"results.npz")==read(G/"score.json")["evidence"][domain],"Test scores")
            pair=[]
            for arm in ("00","model" if test else "20"):
                p=folder/(arm+".npz")
                h=sha(p)
                hashes[p.relative_to(G).as_posix()]=h
                meta=read(p.with_suffix(".json"))
                expected=m["proof"][arm]["raw"] if test else read(G/"paired.json")["raw"][domain][arm]
                require(expected==h==meta["raw"] and meta["setup"]==PLAN and (not test or meta["test"]==HOLD),"Raw hash")
                with np.load(p,allow_pickle=False) as z:
                    require(z["valid"].all() and not z["health"].any(),"Invalid world")
                    row={k:z[k] for k in ("board","role","side","colors","values","delay","params","sensors","tracks",
                                         "action","request","winner","gold_time","native","foul_counts","route")}
                    row.update({k:z[k][:,:STEPS] for k in ("qpos","cmd","velocity","skill","active")})
                    row.update(domain=np.full(len(row["role"]),int(domain=="noise")),test=np.full(len(row["role"]),test),
                               world=np.arange(len(row["role"])))
                    pair.append(row)
            a,b=pair
            keep=b["action"][:,0]==2 if test else np.ones(len(b["board"]),bool)
            if test:
                require(not b["action"][keep,1].any(),"G19 test double intervention")
            for k in ("board","role","side","colors","values","delay","params","sensors"):
                require(np.array_equal(a[k],b[k]),"Reset mismatch")
            for k,steps in (("cmd",24),("skill",24),("qpos",25),("velocity",25),("active",25)):
                require(np.array_equal(a[k][keep,:steps],b[k][keep,:steps]),"Prefix "+k)
            require(np.array_equal(a["cmd"][keep,24,1],b["cmd"][keep,24,1]),"Simultaneous command changed")
            require((a["route"][keep]==20).all() and (b["route"][keep]==20).all(),"Wrong G18 history")
            records.append({k:np.stack((a[k][keep],b[k][keep]),1) for k in a})
    d={k:np.concatenate([r[k] for r in records]) for k in records[0]}
    require(d["board"].shape==(436,2) and d["test"][:,0].sum()==35,"Missing history")
    return {k:np.ascontiguousarray(v.reshape(-1,*v.shape[2:])) for k,v in d.items()},hashes


def run_cpu(d):
    exe=os.environ.get("G20_WARP_PYTHON") or ROOT.parent/".venv-strategy-gpu/Scripts/python.exe"
    env=dict(os.environ,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",
             CUDA_VISIBLE_DEVICES="-1",NUMEXPR_NUM_THREADS="2",PYTHONUTF8="1")
    with TemporaryDirectory() as tmp:
        src=Path(tmp)/"input.npz"
        dst=Path(tmp)/"output.npz"
        np.savez(src,**{k:d[k] for k in ("board","side","role","colors","values","sensors","params","qpos","velocity","active")})
        args=[str(exe),"-B","-u","-m","strategy_v2.g20_audit_cpu",str(src),str(dst)]
        cpu=subprocess.run(args,cwd=ROOT.parent,env=dict(env,G20_AUDIT_CACHE=tmp),stderr=subprocess.PIPE)
        require(cpu.returncode==0,cpu.stderr.decode("utf8",errors="replace"))
        with np.load(dst,allow_pickle=False) as z:
            return dict(z)


def strip(track,start,end,width,over):
    """Inclusive straight-strip tests used by the candidate evaluator at commitment."""
    axis=int(np.argmax(np.abs(end-start)))
    sign=np.sign(end[axis]-start[axis])
    require(sign!=0,"Zero strip")
    u=track[:,axis]*sign
    return ((np.abs(track[:,1-axis]-start[1-axis])<=width)&(u>=start[axis]*sign+145.)&
            (u<=end[axis]*sign+over)&(track[:,4]>=0.)&(track[:,5]>=.14))


def commit_labels(cpu):
    n,m=cpu["skill"].shape
    names=("anchor","slot","variant","start","age","dup","left_out","lane","size","slots","uncertain","tied","alias")
    status={k:np.full((n,m),-1,np.int64) for k in names}
    for i in range(n):
        held=None
        for t in range(m):
            skill=int(cpu["skill"][i,t])
            if skill in (-1,7,8):
                held=None
            elif cpu["commit"][i,t]:
                route=cpu["route"][i,t]
                lc=int(cpu["lc"][i,t])
                slot,variant=lc%32,lc//32
                track=cpu["tracks"][i,t]
                source=cpu["track_id"][i,t]
                if skill==2:
                    mask=strip(track,route[1],route[2],155.,185.)
                    if variant==0:
                        mask|=strip(track,route[4],route[5],155.,185.)
                else:
                    mask=strip(track,route[2],route[3],180.,183.5)
                mapped=source[mask]
                ids=set(map(int,mapped[mapped>=0]))
                anchor=int(source[slot])
                tied=set(np.flatnonzero(cpu["tie"][i,t])%32)
                alias=set(np.flatnonzero(cpu["alias"][i,t])%32)
                held=dict(anchor=anchor,slot=slot,variant=variant,start=t,
                   age=round(1000.*float(track[slot,4])),dup=int(np.sum((source==anchor)&(track[:,4]>=0))>1),
                   left_out=int(not mask[slot]),lane=sum(1<<k for k in ids),size=len(ids),slots=int(mask.sum()),
                   uncertain=int((mapped<0).any() or len(ids)!=len(mapped)),tied=len(tied),alias=len(alias))
            if held is not None:
                for k,v in held.items():status[k][i,t]=v
    return status


def direction(cmd):
    x=cmd[...,0];y=cmd[...,1]
    return np.where(x*x+y*y<.01,0,np.where(abs(x)>=abs(y),np.where(x<0,1,2),np.where(y<0,3,4)))


def derive(d,cpu):
    c=commit_labels(cpu)
    live=d["active"]
    predicted=cpu["cmd"]
    actual=d["cmd"][:,:,1]
    sk=d["skill"][:,:,1]
    errs=np.abs(predicted-actual).max(2)
    errors=np.where(live,errs,0.)
    mismatch=(direction(predicted)!=direction(actual))&live
    observed=np.abs(d["tracks"]-cpu["owntracks"][:,15:25]).max((2,3))
    valid=live[:,15:25]
    c.update(cmd_error=errors,skill_miss=(sk!=cpu["skill"])&live,direction_miss=mismatch,
             track_error=np.where(valid,observed,0.),observed=actual,active=live,skill=sk,
             native_changed=(d["native"][:,0]!=d["cmd"][:,24:28,0]).any(-1)&live[:,24:28],
             pos=d["qpos"][:,24:33,:4],disc=d["qpos"][:,24:33,4:].reshape(len(sk),9,32,3)[:,:,:,:2])
    for k in ("avoid","chosen","switch","nominal","phase","route","commit","me","kin"):
        c[k]=cpu[k]
    for k in ("test","world","board","domain","role","side","delay","action","winner","gold_time"):
        c[k]=d[k]
    return {k:v.reshape(-1,2,*v.shape[1:]) for k,v in c.items()}


def capture():
    OUT.mkdir(exist_ok=True)
    d,h=archive()
    cpu=run_cpu(d)
    c=derive(d,cpu)
    b=BytesIO()
    np.savez_compressed(b,**c)
    save(OUT/"evidence.npz",b.getvalue())
    b=BytesIO()
    extra={k:cpu[k].reshape(-1,2,STEPS) for k in ("stall","timeout","ended","initial","deadline",
            "displacement","check_time","previous","old_phase")}
    np.savez_compressed(b,**extra)
    save(OUT/"mechanics.npz",b.getvalue())
    c.update(extra)
    print("evidence",sha(OUT/"evidence.npz"),"max_error",c["cmd_error"].max(),"wrong_skills",c["skill_miss"].sum(),flush=True)
    return c,h


def first(mask):
    return int(np.flatnonzero(mask)[0]) if np.any(mask) else -1


def fmt_list(z):
    return "|".join(map(str,z))


def fov(pos):
    d=np.abs(pos[:,0]-pos[:,1])
    u=d.max(1)-147.
    v=d.min(1)
    return (u>0)&(v<=u*.90040404)&(u*u+v*v<=1350**2)


def reference_direction(waypoint,location):
    delta=waypoint-location
    r=np.linalg.norm(delta,axis=-1)
    v=np.minimum(650.,np.minimum(r/.15,np.sqrt(3600.*np.maximum(1.,r-10.))))
    return direction(delta*(v/np.maximum(.1,r)/1000.)[:,None]),r


def event_rows(d):
    """One paired history per row. Do not pool holdout and fitting sets."""
    output=[]
    require(not d["skill_miss"].any() and not d["direction_miss"].any() and d["cmd_error"].max()<1e-5,
            "Replay validation failed")
    require(d["track_error"].max()<.001,"Own belief drift")
    for i in range(len(d["test"])):
        rec={k:v[i] for k,v in d.items()}
        side=int(rec["side"][0])
        role=ROLES[rec["role"][0]]
        live=rec["active"].all(0)
        interval=(np.arange(STEPS)>=FORK)&live
        require(live[FORK],"Intervention after first score")
        def diff(k):
            return interval&(rec[k][0]!=rec[k][1])
        def exposed(k,n=0):
            return int(np.any(rec[k][:,interval]>n))
        def different(k):
            return int(diff(k).any())
        nominal=direction(rec["nominal"])
        raw=direction(rec["observed"])
        divergence=interval&(raw[0]!=raw[1])
        early=first(divergence)
        sample=first(divergence&np.isin(np.arange(STEPS),[28,32]))
        same_start=rec["start"][0]==rec["start"][1]
        route_change=(rec["route"][0]!=rec["route"][1]).any((1,2))&interval
        anchor_live=(rec["slot"]>=0).all(0)
        anchor_known=(rec["anchor"]>=0).all(0)
        anchor_change=diff("anchor")&anchor_live&anchor_known
        block_change=diff("lane")&anchor_live
        changed_commit=first(block_change|anchor_change)
        identity_issues=np.any((rec["alias"]>1)|(rec["dup"]>0)|(rec["left_out"]>0)|
                               (rec["uncertain"]>0)|(rec["age"]>0),axis=0)
        solid=anchor_change&~identity_issues
        winner=rec["winner"]==side
        nominal_motion=(nominal[0]!=nominal[1])
        row=dict(set="test" if rec["test"][0] else "fit",domain=("fixed","noise")[rec["domain"][0]],
                 world=int(rec["world"][0]),board=int(rec["board"][0]),side=side,role=role,
                 executed=int(rec["native_changed"][1].any()),both28=int(live[28]),both32=int(live[32]),
                 raw28=fmt_list(raw[:,28]) if live[28] else "",raw32=fmt_list(raw[:,32]) if live[32] else "",
                 t_direction=sample,t_any_direction=early,t_skill=first(diff("skill")),t_phase=first(diff("phase")),
                 t_anchor=first(anchor_change),t_block=first(block_change),t_route=first(route_change),
                 t_recommit=first(interval&(np.arange(STEPS)>24)&rec["commit"].any(0)),
                 t_avoid=first(interval&rec["avoid"].any(0)),t_proposal=first(diff("chosen")),
                 t_explicit=first(diff("switch")),t_stall=first(diff("stall")),
                 t_route_avoid_free=first(divergence&~rec["avoid"].any(0)),
                 anchor_only=int(anchor_change.any() and not different("skill")),
                 block_only=int(block_change.any() and not anchor_change.any()),
                 alias=exposed("alias",1),dup=exposed("dup"),uncertain=exposed("uncertain"),stale=exposed("age"),
                 anchor_unavailable=int((interval&~anchor_live).any()),
                 origin_missing=int((interval&anchor_live&~anchor_known).any()),
                 anchor_strict=int(solid.any()),non_anchor_skill=int((diff("skill")&~anchor_live).any()),
                 anchor_changed_before_sample=int(sample>=0 and 0<=first(anchor_change)<=sample),
                 gain=int(winner[1])-int(winner[0]),winner=fmt_list(rec["winner"]),
                 reason="",first_any_same_unblocked="",immediate_avoidance="",same_residual_direction="",
                 rival_displacement_mm="",residual_shift_mm="",fov="",sample_phase="",sample_anchor="",
                 sample_start="",sample_skill="",sample_same_path="",sample_waypoints="",sample_position="",
                 retarget_skill="",retarget_cause="",retarget_age="",retarget_start="",retarget_anchor="",
                 retarget_strip="",retarget_ambiguity="",retarget_drift_mm="",retarget_check_time="")
        row.update(pre_anchor=fmt_list(rec["anchor"][:,24]),overlap="",union="",retained_0="",retained_1="",
                   previous_in_both="",slot_at_anchor="",same_slot_new_id="",same_id_new_slot="",
                   skill_at_direction="",anchor_at_direction="")
        if anchor_change.any():
            t=first(anchor_change)
            u,v=map(int,rec["lane"][:,t])
            a,b=map(int,rec["anchor"][:,t])
            prev=int(rec["anchor"][0,24])
            row.update(overlap=(u&v).bit_count(),union=(u|v).bit_count(),
                       retained_0=(v>>a)&1,retained_1=(u>>b)&1,
                       previous_in_both=((u&v)>>prev)&1 if prev>=0 else "",
                       slot_at_anchor=fmt_list(rec["slot"][:,t]),same_slot_new_id=int(not diff("slot")[t]))
        row["same_id_new_slot"]=int((anchor_known&~anchor_change&diff("slot")).any())
        if sample>=0:
            t=sample
            phase=rec["phase"][:,t]
            avoid=rec["avoid"][:,t]
            pos=rec["pos"][:,t-24].reshape(2,2,2)*1000.
            physical=pos[:,1-side]
            sensor=rec["me"][:,t]
            offset=sensor-physical
            same_route=not route_change[t]
            live_path=(phase>=0).all() and (phase<6).all() and (rec["skill"][:,t]>=0).all()
            loc=np.round(sensor,2).tolist()
            row.update(skill_at_direction=int(diff("skill")[t]),anchor_at_direction=int(anchor_change[t]),
                       sample_phase=fmt_list(phase),sample_anchor=fmt_list(rec["anchor"][:,t]),
                       sample_start=fmt_list(rec["start"][:,t]),sample_skill=fmt_list(rec["skill"][:,t]),
                       sample_same_path=int(same_route),sample_position=str(loc),fov=fmt_list(fov(pos).astype(int)),
                       rival_displacement_mm=round(float(np.linalg.norm(physical[0]-physical[1])),3),
                       residual_shift_mm=round(float(np.linalg.norm(offset[0]-offset[1])),3),
                       immediate_avoidance=int(avoid.any() and not nominal_motion[t]))
            if live_path:
                pts=rec["route"][np.arange(2),t,phase]
                row["sample_waypoints"]=str(np.round(pts,2).tolist())
                expected,r=reference_direction(pts,sensor)
                require(np.array_equal(expected,nominal[:,t]),"Nominal direction")
            if avoid.any():
                row["reason"]="avoid" if not nominal_motion[t] else "avoid_mixed"
            elif not live_path:
                row["reason"]="terminal_or_cruise"
            elif not same_route or not same_start[t]:
                row["reason"]="new_route"
            elif not np.array_equal(pts[0],pts[1]):
                row["reason"]="waypoint"
            else:
                row["reason"]="position"
                alternative,r=reference_direction(pts,physical+offset[0])
                if (r>=34.).all():
                    row["same_residual_direction"]=int(alternative[0]!=alternative[1])
            if early>=0:
                row["first_any_same_unblocked"]=int(not route_change[early] and same_start[early] and not rec["avoid"][:,early].any())
        if changed_commit>=0:
            t=changed_commit
            reasons=[]
            for arm in range(2):
                if not rec["commit"][arm,t]:
                    reasons.append("continue")
                else:
                    why=[k for k in ("stall","timeout","switch","ended","initial") if rec[k][arm,t]]
                    require(why,"Unexplained commit")
                    reasons.append("+".join(why))
            def strip_ids(mask):
                return ",".join(str(j) for j in range(32) if mask&(1<<j))
            row.update(retarget_skill=fmt_list(rec["skill"][:,t]),retarget_anchor=fmt_list(rec["anchor"][:,t]),
                retarget_cause=fmt_list(reasons),retarget_age=fmt_list(rec["age"][:,t]),
                retarget_start=fmt_list(rec["start"][:,t]),retarget_ambiguity=int(identity_issues[t]),
                retarget_strip=fmt_list(strip_ids(m) for m in rec["lane"][:,t]),
                retarget_drift_mm=fmt_list(f"{z:.2f}" for z in rec["displacement"][:,t]),
                retarget_check_time=fmt_list(f"{z:.2f}" for z in rec["check_time"][:,t]))
        output.append(row)
    return output


def counts(rows):
    def count(pred):
        return sum(int(bool(pred(a))) for a in rows)
    def boards(pred):
        return len({a["board"] for a in rows if pred(a)})
    s=dict(n=len(rows),boards=boards(lambda a:True),gain=sum(a["gain"] for a in rows),
           wins_gained=count(lambda a:a["gain"]>0),wins_lost=count(lambda a:a["gain"]<0),
           direction_boards=boards(lambda a:a["t_direction"]>=0),
           skill_boards=boards(lambda a:a["t_skill"]>=0),
           anchor_boards=boards(lambda a:a["t_anchor"]>=0),
           both=count(lambda a:a["t_direction"]>=0 and a["t_skill"]>=0),
           direction_and_anchor=count(lambda a:a["t_direction"]>=0 and a["t_anchor"]>=0),
           skill_and_anchor=count(lambda a:a["t_skill"]>=0 and a["t_anchor"]>=0),
           blind_to_sampling=count(lambda a:a["t_direction"]<0 and a["t_any_direction"]>=0),
           first_any_same_unblocked=count(lambda a:a["first_any_same_unblocked"]==1),
           position_still_diff=count(lambda a:a["same_residual_direction"]==1),
           position_now_same=count(lambda a:a["same_residual_direction"]==0),
           avoid_only=count(lambda a:a["immediate_avoidance"]==1),
           explicit_replan=count(lambda a:"switch" in a["retarget_cause"]),
           stalled_replan=count(lambda a:"stall" in a["retarget_cause"]),
           shared_strip=count(lambda a:a["overlap"]!="" and a["overlap"]>0),
           previous_in_both=count(lambda a:a["previous_in_both"]==1),
           retained_0=count(lambda a:a["retained_0"]==1),
           same_slot_new_id=count(lambda a:a["same_slot_new_id"]==1),
           same_id_new_slot=count(lambda a:a["same_id_new_slot"]==1),
           anchor_at_direction=count(lambda a:a["anchor_at_direction"]==1),
           skill_at_direction=count(lambda a:a["skill_at_direction"]==1))
    for k in ("executed","both28","both32","alias","dup","uncertain","stale","anchor_only","block_only",
              "origin_missing","anchor_unavailable","anchor_strict","anchor_changed_before_sample"):
        s[k]=count(lambda a:a[k])
    for k in ("direction","any_direction","anchor","block","skill","phase","route","recommit",
              "avoid","proposal","explicit","stall"):
        s[k]=count(lambda a:a["t_"+k]>=0)
    s["first"]={k:count(lambda a:a["reason"]==k) for k in
                ("avoid","avoid_mixed","terminal_or_cruise","new_route","waypoint","position")}
    return s


def summarize(d,rows):
    test=d["test"][:,0]
    fit=~test
    noop=~d["native_changed"][:,1].any(1)
    require(not (noop&test).any() and noop.sum()==104,"Unexpected choice mask")
    require(not d["native_changed"][:,0].any(),"Baseline intervention")
    require(len(set(d["board"][test,0])&set(d["board"][fit,0]))==0,"Train/holdout leakage")
    for k in ("phase","route","anchor","commit","me","avoid","switch","chosen","lane","skill","observed"):
        require(np.array_equal(d[k][:,0,:25],d[k][:,1,:25]),"Divergent prefix "+k)
    for k in ("active","skill","observed","winner","gold_time","pos","disc","route","anchor","phase",
              "lane","commit","me","avoid","switch","chosen"):
        require(np.array_equal(d[k][noop,0],d[k][noop,1]),"No-op divergence "+k)
    groups={"test":test,"fit":fit,"fit_executed":fit&~noop,"fit_noop":noop}
    for name in ("test","fit_executed"):
        for j,domain in enumerate(("fixed","noise")):
            groups[name+"_"+domain]=groups[name]&(d["domain"][:,0]==j)
        for j,role in enumerate(ROLES):
            groups[name+"_"+role]=groups[name]&(d["role"][:,0]==j)
    stats={}
    for label,mask in groups.items():
        s=counts([rows[i] for i in np.flatnonzero(mask)])
        s.update(histories=int(2*mask.sum()),live_ticks=int(d["active"][mask].sum()),
                 direction_miss=int(d["direction_miss"][mask].sum()),skill_miss=int(d["skill_miss"][mask].sum()),
                 max_command_error=float(d["cmd_error"][mask].max()),max_track_error=float(d["track_error"][mask].max()))
        for t in (28,32):
            raw=direction(d["observed"][:,:,t])
            valid=mask&d["active"][:,:,t].all(1)
            direct=valid&(raw[:,0]!=raw[:,1])
            anchor=d["anchor"][:,:,t]
            delta=(anchor>=0).all(1)&(anchor[:,0]!=anchor[:,1])
            s[f"checkpoint_{t}"]=dict(live=int(valid.sum()),different=int(direct.sum()),
                                       different_with_anchor=int((direct&delta).sum()))
        stats[label]=s
    return stats


def check_archive_cases(rows):
    events=[e for e in read(G/"cases.json")["events"] if e["plan"]=="20"]
    ref={(e["board"],e["side"],e["role"]):(e["direction"],e["skill"],e["gain"]) for e in events}
    calc={(e["board"],"红白"[e["side"]],e["role"]):(e["t_direction"]>=0,e["t_skill"]>=0,e["gain"])
          for e in rows if e["set"]=="test"}
    require(len(events)==len(ref)==35 and calc==ref,"G19 cases mismatch")
    require(read(G/"holdout.json")["n"]==1536,"G19 denominator")


def report(stats,rows):
    h=stats["test"]
    fit=stats["fit_executed"]
    hold=[r for r in rows if r["set"]=="test"]
    details=[r for r in hold if r["t_anchor"]>=0]
    jitter=[r for r in hold if r["same_residual_direction"]==0]
    require((h["direction"],h["skill"],h["both"],h["anchor"],h["gain"],h["first"]["waypoint"],
             h["first"]["position"],h["anchor_at_direction"],h["avoid"])==(16,3,2,4,-2,10,6,0,0),
            "Holdout diagnostic mismatch")
    require(len(jitter)==1 and jitter[0]["board"]==51220039 and jitter[0]["fov"]=="0|1","Localization check")
    lines=["# 金球早横让后，对手改变了什么","",
        f"**G19 留出组有 {h['direction']} 对在检查点改向。首次改向时，{h['first']['waypoint']} 对已经走到同一路线的不同航点，"
        f"{h['first']['position']} 对仍瞄准同一航点，但对手车位置不同。** 逐拍重建没发现首次改向前已更换目标锚点，也没有触发 328 mm 执行避让。"
        "到 4.80 秒时，4 对的路线和计划推块有别，都保留了介入前锚点的检测来源。只能说重选了路线，不能据此断言对手放弃了原来的棋。","",
        "这是对既有模拟轨迹的事后审核。G19 留出共 1,536 个起点，模型选择早横让并实际改变指令的仅 35 对，来自 11 个棋阵。"
        "此子组多赢 4 局、少赢 6 局，合计少赢 2 局。同一棋阵在不同控制器上会重复，样本不足以证明诱导对手有收益。","",
        "## 对照与证据","",
        "- 对照沿用 G18 在第 20 拍已经换线的策略。处理组在第 24 拍（3.60 秒）另加早横让，第 32 拍不再干预。两组起点、传感器、物理参数、介入前轨迹和第 24 拍对手指令一致。",
        "- **原始日志**给出对手执行技能、速度指令、棋局活动标志与赛果。方向是速度指令主轴，速度小于 0.1 m/s 记停。第 28、32 拍（4.20、4.80 秒）任一共同存活检查点不同算改向。技能按第 24 至 32 拍共同存活的每拍检查。35 条记录逐一对齐 G19 cases.json。",
        f"- **CPU 推断**沿归档物理轨迹逐拍重建观测、对手控制器及技能执行过程，未重新模拟动力学。872 条轨迹共 {h['live_ticks']+stats['fit']['live_ticks']:,} 个活跃拍，技能、方向均零处不符，"
        f"速度指令最大分量误差 {max(h['max_command_error'],stats['fit']['max_command_error']):.3g} m/s。我方第 15 至 24 拍已存跟踪字段最大绝对误差 {max(h['max_track_error'],stats['fit']['max_track_error']):.3g}。"
        "对手隐藏路线没有独立的原始真值，输出吻合不能唯一确定内部状态。",
        "- 对手用仿真雷达跟踪对车，棋子仍靠相机。按技能真正提交时的候选得分取首个最高分，记录当时的轨迹槽与最后一次写入该槽的仿真棋号。后者通过相同帧的检测排列及唯一坐标匹配追溯，不按距离硬配。只在重新提交时更新，不把每拍提案当成换线。",
        "- 计划推块指提交时评分所用的直推带或 L 形两段覆盖的检测来源集合。它不是实际接触或得分归属。失效槽、老观测、相同物体的重号、同分同路线的多个锚点会限制判断。无锚技能不填棋号。",
        "- 328 mm 指对手执行器的前瞻避让分支，已与 portable.skills 的线段判断交叉检查。它不包括候选路线生成时的绕行过滤、车身接触、棋堆阻力等其他机制。","",
        "## 在同一个起点上比较","",
        "|数据|起点 / 棋阵|4.80 秒双方分支仍有效|两检查点改向|逐拍改向|技能不同|锚点不同|计划推块不同|净增胜|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,key in (("留出标准","test_fixed"),("留出扰动","test_noise"),("留出共计","test"),
                      ("训练请求","fit"),("训练实际执行","fit_executed"),("训练未执行","fit_noop")):
        s=stats[key]
        lines.append(f"|{label}|{s['n']} / {s['boards']}|{s['both32']}|{s['direction']}|{s['any_direction']}|{s['skill']}|{s['anchor']}|{s['block']}|{s['gain']:+d}|")
    lines.extend(["",
        "留出组第 28 拍有 7 对改向，第 32 拍有 11 对，两次都不同的有 2 对。只看这两拍会漏掉棋阵 51220030 上 PPO、BR2、BR3 的第 31 拍短暂改向。方向与技能都不同的有 2 对，仅方向不同的有 14 对，仅技能不同的有 1 对。"
        "18 对的技能提案至少一次不同，实际执行的技能只在 3 对不同。","",
        "### 首次检查点改向时，执行器实际在做什么","",
        "|数据|改向|避让前同向|避让前也异向|无避让且提交路线有别|同路线不同航点|同航点位置差|",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for label,s in (("留出",h),("训练实际执行",fit)):
        a=s["first"]
        require(not a["terminal_or_cruise"],"Check inactive route category")
        lines.append(f"|{label}|{s['direction']}|{a['avoid']}|{a['avoid_mixed']}|{a['new_route']}|{a['waypoint']}|{a['position']}|")
    lines.extend(["",
        "前两列避让类型均要求至少一条分支调用执行避让。第一类在当前拍移除该分支后两条名义指令会同向，第二类名义方向原本就不同。只测试当前拍，不复推之后的物理轨迹。训练集 104 个未执行请求的负对照在位置、棋子、指令、技能、路线、锚点与最终结果上均一致。",
        f"训练实际执行组有 {fit['anchor']} 对锚点不同，其中 {fit['anchor_only']} 对执行技能始终相同。首次方向检查点有差异时，只有 {fit['anchor_at_direction']}/{fit['direction']} 对当拍锚点也不同。还有 {fit['block_only']} 对锚点未变但推块集合有别。训练和留出选择条件不同，不能把两组比例合并外推。","",
        "### 四个重选样本","",
        "下表斜杠前后依次为 G18 对照和早横让。棋号从 0 开始。交并数按两条计划推块的检测来源集合计算。","",
        "|域 / 行号|棋阵与对手|首次改向检查点|首次换锚|原锚|两路线锚|两技能|重选原因|交集 / 并集|净增胜|",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"])
    for r in details:
        why=r["retarget_cause"].replace("switch","主动").replace("stall","停滞").replace("continue","延续")
        lines.append(f"|{r['domain']} / {r['world']}|{r['board']} {r['role']}|{r['t_direction'] if r['t_direction']>=0 else '无'}|{r['t_anchor']}|{r['pre_anchor'].split('|')[0]}|{r['retarget_anchor'].replace('|',' / ')}|{r['retarget_skill'].replace('|',' / ')}|{why.replace('|',' / ')}|{r['overlap']} / {r['union']}|{r['gain']:+d}|")
    lines.extend(["",
        "- 棋阵 51220051 的三个对手第 26 拍就短暂异向，第 28 拍再次异向，第 30 拍才重选。第 20 至 30 拍，对手估计位移分别为 73.76 和 19.49 mm。早横让分支触发 35 mm 停滞判断，未请求主动切换、未超时、未走完。PPO 保持同技能，BR2 和 BR3 从 10 变成 0。三对赛果均不变。",
        "- 棋阵 51210049 的 RAID 在第 32 拍是对照主动切换，早横让分支仍沿原线。两次检查点方向都相同，赛果由负转胜。在这个棋阵，其他三个控制器也由负转胜，未发生锚点变化。不能把额外胜局归功于对手换锚。",
        "- 四对中，第 24 拍锚点的来源棋号都仍在两条路线的计划推块里。RAID 和 BR2/BR3 至少一侧有同分、同路线的多个候选锚；PPO 新锚的检测已旧 300 ms，且多个跟踪槽指向同一来源。若要求两侧均新鲜、无重号、无同路线并列锚且推块来源无歧义，4 对里无一通过。这个严格筛查只标记证据强弱，不删样本。",
        f"- **定位敏感性**。同航点的 6 对中，用对照的当拍定位残差替换另一侧的残差、固定当前航点和实际车位，5 对仍会异向。唯一例外是扰动域行 {jitter[0]['world']} 的 51220039 BR3。第 32 拍，双方分支相机对车可见性不同，定位残差相差 {jitter[0]['residual_shift_mm']:.1f} mm。mini_kernels 中可见时额外取一次随机数，会影响本车 Y 误差。这只是单拍敏感性，未重跑成败。","",
        "## 新采集建议","",
        "按对手和控制拍保存三层记录。第一层是可观测位姿、观测时间戳、可见性和我方历史动作。第二层在提交前记录请求技能、切换位、旧技能与阶段、停滞检查位置和时刻、截止时间，在提交后存实际技能、提交编号、六航点、所走阶段、躲避前后指令与避让位。第三层只供离线评测，在提交时保存候选索引、并列锚、轨迹槽及最近检测来源、推块成员和匿名身份是否失效。若要认定真实推走哪枚棋，另记物理接触对、法向冲量及棋子入门时间。后两层不能当车端输入。","",
        "## 复算与文件","",
        "在项目根目录执行 `python -B -m strategy_v2.g20_audit --check`，只需 NumPy 即可核对两份证据摘要并重算表格。执行 `python -B -m strategy_v2.g20_audit` 会先核验 G19 封存数据、历史模型和程序，再用 Warp CPU 重建。默认使用项目虚拟环境，可通过 G20_WARP_PYTHON 指定解释器。两个入口都不覆盖不同内容的归档。","",
        "[配对明细](pairs.csv) · [汇总和摘要](audit.json) · [观测与重建](evidence.npz) · [执行器计时状态](mechanics.npz)","",
        "CSV 的 world 为对应域内原始 npz 行号，side 为我方红 0、白 1。竖线前后依次为对照与横让，t_ 前缀为首次差异或事件的控制拍，−1 表示观察窗内未见。raw28 与 raw32 用世界坐标编码，0 停、1 负 X、2 正 X、3 负 Y、4 正 Y。方向变化与 G19 按执方翻转 X 后相同。CSV 的 retarget 列记录首次锚点或推块改变的时刻，overlap 与 union 取首次锚点变化时。缺失留空。计时器单位为秒，航点和车载定位为毫米，原始 pos 与 disc 为米，速度为米每秒。证据数组前两维依次为配对行、分支，pos 与 disc 仅保存第 24 至 32 拍，其他时序除 track_error、native_changed 外从第 0 拍至第 32 拍。"])
    return "\n".join(lines)+"\n"


EVIDENCE={"evidence.npz":"23df961a04a5787e6868aa808764df9c5f84290836d60ce447689eaa19049343",
          "mechanics.npz":"f1ce7711c7e1a3ae9b54e4c723b9364ad09d035cfd686143df1fad9226ffddd2"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true",help="Verify local evidence and recompute without simulator or raw cases")
    args=p.parse_args()
    if args.check:
        manifest=read(OUT/"audit.json")
        hashes=manifest["raw"]
        d={}
        for name,key in EVIDENCE.items():
            require(sha(OUT/name)==key,"Evidence mismatch "+name)
            with np.load(OUT/name,allow_pickle=False) as z:
                d.update(dict(z))
    else:
        d,hashes=capture()
        require(all(sha(OUT/name)==key for name,key in EVIDENCE.items()),"Regenerated evidence mismatch")
        hashes["cases.json"]=sha(G/"cases.json")
        hashes["score.json"]=sha(G/"score.json")
    rows=event_rows(d)
    if not args.check:
        check_archive_cases(rows)
    stats=summarize(d,rows)
    stream=StringIO(newline="")
    csvout=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    csvout.writeheader()
    csvout.writerows(rows)
    files={"pairs.csv":stream.getvalue().encode("utf-8-sig"),"report.md":report(stats,rows).encode("utf8")}
    result=dict(scope="Post-hoc G19 early yield. Rival targets reconstructed, not logged.",
                commands={"replay":"python -B -m strategy_v2.g20_audit","portable":"python -B -m strategy_v2.g20_audit --check"},
                dataset={"paired":PAIRED,"test":HOLD,"protocol":PLAN},
                raw=hashes,source={p.name:sha(p) for p in (ROOT/"g20_audit.py",ROOT/"g20_audit_cpu.py")},
                evidence=EVIDENCE,files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},groups=stats)
    files["audit.json"]=(json.dumps(result,indent=2,ensure_ascii=False,sort_keys=True)+"\n").encode("utf8")
    for name,data in files.items():
        if args.check:
            require((OUT/name).read_bytes()==data,"Summary mismatch "+name)
        else:
            save(OUT/name,data)
    print("verified",OUT,len(rows),"paired starts",sum(v["live_ticks"] for k,v in stats.items()
          if k in ("test","fit")),"active opponent ticks",flush=True)


if __name__=="__main__":
    main()
