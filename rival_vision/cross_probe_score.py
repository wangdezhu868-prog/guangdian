"""Independent camera, tracker, action and physical trace checks. No hardware calls."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import cv2
import numpy as np

from hardware_v3.rival.tracker import RivalTracker
from hardware_v3.stop.log import check
from . import cross_probe as p, cross_probe_run as runs
from .front_probe import history, offsets
from .paired_fix import fingerprint

MS=p.m.MS
END=150*p.c.TICKS


def plain(v):
    return json.loads(json.dumps(v,allow_nan=False))


def audit_tracker(world,car,z,*,pixels=False):
    lenses,planes,centers=world.rig
    tracker=RivalTracker(planes,centers=centers,min_score=p.THRESHOLD,sigma_accel=4500.)
    if pixels:
        cfg=dict(profiles={k:l["profile"] for k,l in lenses.items()},source="synthetic")
        warp=p.c.closed_loop.calibrate.prepare(cfg,"front",lenses["front"])
        p.c.crossing_judge.verify_frames(world,z,p.m.BEGIN,MS)
    check(len(z["frame_trace"])==2*len(z["paired"]),"missing main detector pass")
    j=0
    def step(item,t,now,extra):
        pose=[*car.history[t//5],0.]
        seconds=t/1000
        rows=item["detections"]
        check(len(set(d["camera"] for d in rows))==len(rows) and
              all(d["camera"] in (("front",) if extra else ("front","rear")) and
                  d["time_s"]==seconds and p.THRESHOLD<=d["confidence"]<=1. for d in rows),
              "wrong detector timestamp or threshold")
        if extra:
            check(item["sensor_ns"]==t*MS and item["ready_ns"]==now*MS and item["pose"]==pose and
                  item["rectified"]==item["image"],"wrong extra view")
            if pixels:
                raw=world.front(pose,seconds)[0]
                check(sha256(raw.tobytes()).hexdigest()==item["image"] and
                      sha256(cv2.remap(raw,*warp,cv2.INTER_LINEAR).tobytes()).hexdigest()==item["rectified"],
                      "wrong intermediate pixels")
        check(tracker.now<=now/1000 and tracker.last<seconds,"noncausal measurement")
        fix=tracker.update(rows,lambda q:pose if q==seconds else None,now/1000)
        check(history(tracker)==item["state"],"inconsistent tracker state")
        if extra:
            check(item["internal_fix"]==(fix is not None),"changed internal result")
        return None if fix is None else plain(vars(fix))
    for i,pair in enumerate(z["paired"]):
        base=i*150
        for ts,ready in offsets(p.ARMS[z["arm"]][0],base):
            check(j<len(z["extra"]) and ts<base+50 and base<ready<base+60,"extra frame unavailable")
            step(z["extra"][j],ts,ready,True)
            j+=1
        views=z["frame_trace"][2*i:2*i+2]
        check({q["camera"] for q in views}=={"front","rear"},"missing camera")
        for q in views:
            rows=[d for d in pair["detections"] if d["camera"]==q["camera"]]
            check(q["elapsed_ns"]==(base+50)*MS and q["rival_count"]==len(rows) and
                  q["rival_sha256"]==fingerprint(rows) and
                  q["pose"]==[*car.history[(base+50)//5],0.],"detector tap mismatch")
        fix=step(pair,base+50,base+135,False)
        row=z["rows"][i+1]
        check(fix==row["observation"]["fix"],"different paired fix")
        use=(row["policy_use"] or {}).get("fix")
        check((fix is None)==(use is None),"missing or unpaired publication")
        if fix:
            check(use==dict(exposure_ns=p.m.BEGIN+(base+50)*MS,ready_ns=p.m.BEGIN+(base+135)*MS,
                            delivered_ns=p.m.BEGIN+(base+150)*MS),"wrong used timestamp")
    check(j==len(z["extra"]),"unconsumed front probe")


def measure(z,pixels=False):
    world,car,calls=p.replay(z)
    audit_tracker(world,car,z,pixels=pixels)
    present=z["rival"]!="absent"
    positions=np.asarray(car.history)
    end=(len(positions)-1)*5
    if present:
        truth=np.array([p.c.path(z["rival"],z["dx"],i/200) for i in range(len(positions))])
        rel=truth-positions
        def hit(pad):
            return next((j*5 for j,(a,b) in enumerate(zip(rel,rel[1:]),1)
                         if p.guard.geo.crosses(a,b,pad)),None)
        danger,touch=hit(328.),hit(294.)
        margin=round(float(np.max(np.abs(rel),axis=1).min())-328.,3)
    else:
        danger=touch=margin=None
    detections=[]
    for j,row in enumerate(z["rows"][:-1]):
        if not calls[j]["new_fix"]:
            continue
        fix=row["observation"]["fix"]
        stamp=round(1000*fix["time_s"])
        check(j*150-stamp==100,"unexpected fix age")
        err=vel=visible=None
        if present:
            err=round(math.dist(fix["xy"],truth[stamp//5]),3)
            actual=p.c.transverse_speed(z["rival"],stamp/1000)
            vel=round(math.dist(fix["velocity"],(0.,actual)),3)
            tag=world.front(positions[stamp//5],stamp/1000)[1]
            visible=bool(tag[0]) and fix["cameras"]==["front"]
        detections.append(dict(at_ms=j*150,exposure_ms=stamp,position_error_mm=err,
                               velocity_error_mm_s=vel,complete=visible))
    overrides={};released=[];last=None
    for i,s in enumerate(z["moving_samples"]):
        label=s["motion"]["guard"]["action"]
        if label!="native":
            overrides.setdefault(label,[]).append(i*150)
        if last not in (None,"native") and label=="native" and calls[i]["new_fix"]:
            released.append(i*150)
        last=label
    times=[r["at_ms"] for r in detections]
    reacq=[b for a,b in zip(times,times[1:]) if b-a>=450]
    target=[750.,1000.]
    def progress(t):
        return round(300.-math.dist(positions[t//5],target),3) if t<=end else None
    return dict(end_ms=end,reason=z["end_reason"],first_328_ms=danger,first_294_ms=touch,
                buffer_mm=margin,complete_clear=(end==END and danger is None and touch is None),
                progress_600_mm=progress(600),progress_end_mm=progress(END),
                end_offset_mm=(positions[-1]-p.c.OWN).round(3).tolist(),extra_frames=len(z["extra"]),
                extra_hits=sum(bool(q["detections"]) for q in z["extra"]),
                pair_hits=sum(bool(q["detections"]) for q in z["paired"]),
                fixes=detections,first_ms=times[0] if times else None,
                reacquired_ms=reacq,released_ms=released,overrides=overrides,
                nonzero_after_release=any(max(car.speeds[(t+10)//5:(t+150)//5+1],default=0.)>.005 for t in released))


def summarize(rows):
    def median(xs):
        return round(float(np.median(xs)),3) if xs else None
    good=[r for r in rows if r["complete_clear"]]
    fixes=[e for r in rows for e in r["fixes"]]
    return dict(n=len(rows),end_reasons=dict(Counter(r["reason"] for r in rows)),
        confirmed=sum(bool(r["fixes"]) for r in rows),by450=sum((r["first_ms"] or 9999)<=450 for r in rows),
        reacquired=sum(bool(r["reacquired_ms"]) for r in rows),released=sum(bool(r["released_ms"]) for r in rows),
        moved_after=sum(bool(r["nonzero_after_release"]) for r in rows),
        guard=sum(r["first_328_ms"] is not None for r in rows),
        touch=sum(r["first_294_ms"] is not None or r["reason"]=="contact" for r in rows),
        complete_clear=len(good),clear_with_fix=sum(bool(r["fixes"]) for r in good),
        total_fixes=len(fixes),clipped=sum(q["complete"] is False for q in fixes),
        med_err_mm=median([q["position_error_mm"] for q in fixes if q["complete"]]),
        med_speed_err=median([q["velocity_error_mm_s"] for q in fixes if q["complete"]]),
        med_600_mm=median([r["progress_600_mm"] for r in rows if r["progress_600_mm"] is not None]),
        med_clear_end_mm=median([r["progress_end_mm"] for r in good]),
        extra_frames=sum(r["extra_frames"] for r in rows))


def compare(first,second,n):
    for key,size in (("rows",n+1),("frame_trace",2*n),("paired",n)):
        check(first[key][:size]==second[key][:size],"different causal prefix "+key)
    check(first["moving_samples"][:n]==second["moving_samples"][:n],"different prefix motion")


def report(dest=p.ROOT/"matches",*,pixels=False):
    protocol=runs.protocol()
    manifest=json.loads((dest/"finished.json").read_bytes())
    hashes=manifest.pop("files")
    check(json.loads((dest/"protocol.json").read_bytes())==manifest==protocol and
          set(hashes)=={s+".json.gz" for s in protocol["cases"]},"wrong protocol or missing cases")
    table={};groups={};prefixes={}
    for k in runs.design():
        seed,dx,rival,arm,mode=k
        name=runs.key(k)
        path=dest/(name+".json.gz")
        check(hashes[path.name]==runs.digest(path),"changed trace")
        z=runs.unpack(path)
        runs.identity(z,k,protocol["models"])
        case=measure(z,pixels)
        if (seed,dx)==runs.ORIGINAL and arm=="native" and mode=="fixed":
            old=json.loads((p.ROOT.parent/"cross_drive/matches"/f"free_{rival}_native.json").read_bytes())
            check(all(z[f]==old[f] for f in ("rows","frame_trace","commit_heads","end_reason","weights")),
                  "failed to reproduce original fixture")
        if rival=="continue":
            prefixes[seed,dx,arm,mode]=z
        elif rival=="return":
            compare(prefixes.pop((seed,dx,arm,mode)),z,4)
        group="empty" if rival=="absent" else "weak" if mode=="weak" else (
            "reference" if (seed,dx)==runs.ORIGINAL else "new")
        table[name]=case
        groups.setdefault(group,{}).setdefault(arm,[]).append(case)
    check(not prefixes,"unpaired history")
    totals={g:{a:summarize(rows) for a,rows in v.items()} for g,v in groups.items()}
    return dict(source="synthetic",sent_frames=0,manifest=runs.digest(dest/"finished.json"),
                totals=totals,table=table)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=p.ROOT/"matches")
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--pixels",action="store_true")
    args=cli.parse_args()
    result=report(args.dest,pixels=args.pixels)
    target=args.dest.parent/"score.json"
    if args.save:
        p.c.write(target,result,False)
    check(json.loads(target.read_bytes())==result,"summary drift")
    print(len(result["table"]),"recordings")
    for arm,r in result["totals"]["new"].items():
        print(arm,r)
