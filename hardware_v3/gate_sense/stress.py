"""Deterministic sensor injection, no physics or simulator identifiers."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import argparse,math
import cv2
import numpy as np
from hardware_v3.field.session import write
from hardware_v3.rival.tracker import PoseBuffer
from strategy_v2.mind_camera import combine
from vision.detect import rotation
from .geometry import nominal,to_world,LENSES,margin,in_body
from .observer import GateObserver,ErrorBudget

REGIONS=nominal()
SCENES=("clear","drops","occlusion","near_miss","side","bias","contact","stack")
SETTINGS=dict(frame_rate_hz=20,skew_ms=6,latency_ms=46,
              normal_sigma_mm=4.,normal_xy_bias_sigma_mm=5.,normal_yaw_bias_sigma_deg=.4,
              drop_group_probability=.24,drop_detection_probability=.23,drop_late_probability=.1)


def true_pose(t,white,contact):
    depth=(383.5 if contact else 737.+18*math.sin(t*2.))
    return (3000-depth if white else depth,1000.+12*math.sin(t),0. if white else 180.)


def target(t,scene,white):
    u=float(np.interp(t,[0,.55,1.40,2.45,3.30,4.1],[0,0,1,1,0,0]))
    x=444.-150.*u
    y=951.
    if scene=="side": x,y=262.,661.+148.*u
    if scene=="near_miss": x=371.
    if scene=="contact": x,y=203.,1000.
    if scene=="stack": x,y=214.,960.
    return np.array([3000.-x if white else x,y])


def observe(t,scene,white,pose,rng):
    team,wrong=("white","red") if white else ("red","white")
    frames={}
    contact=scene=="contact"
    for key,delay in [("front",0.),("near",.006)]:
        stamp=t+delay
        actual=true_pose(stamp,white,contact)
        noisy=pose(stamp)
        poly=REGIONS[key].astype(np.float32)
        records=[]
        primary=target(stamp,scene,white)
        distractor=[3000-120. if white else 120.,1110.]
        # A rival-color pawn in our goal must never count against us.
        for idx,(point,label) in enumerate([(primary,(team,"rook")),(distractor,(wrong,"pawn"))]):
            point=np.array(point)
            local=(point-actual[:2])@rotation(actual[2])
            if scene=="stack" and idx==0:
                # A second piece beneath raises the observed top from 17 to 34 mm.
                camera=np.asarray(LENSES[key])
                local=camera+(local-camera)*(240.-17.)/(240.-34.)
            if cv2.pointPolygonTest(poly,tuple(local),False)<0 or in_body(point,actual):
                continue
            if idx==0 and scene=="occlusion" and (1.03<stamp<1.65 or 2.72<stamp<3.06): continue
            if scene=="drops" and rng.random()<.23: continue
            noisy_local=local+rng.normal(size=2)*4
            if cv2.pointPolygonTest(poly,tuple(noisy_local),False)<0: continue
            xy=to_world(noisy,noisy_local)
            conf=.92
            if scene=="drops" and rng.random()<.10:
                label=(wrong,"rook") if idx==0 else (team,"pawn")
            if scene=="drops" and rng.random()<.08: conf=.56
            records.append(dict(team=label[0],kind=label[1],team_confidence=conf,kind_confidence=conf,
                   confidence=conf,x=float(xy[0]),y=float(xy[1])))
        frames[key]=(stamp,dict(units="mm",frame="field",pieces=records,
                 visible_polygon_mm=to_world(noisy,poly).tolist()))
    times={k:v[0] for k,v in frames.items()}
    return (1,combine(frames),[],times)


def counts(expected,measured):
    left=list(expected)
    delays=[]
    for t,direction in measured:
        match=next((a for a in left if a[1]==direction and -.10<=t-a[0]<=.60),None)
        if match:
            delays.append(t-match[0])
            left.remove(match)
    return Counter(truth=len(expected),events=len(measured),correct=len(delays),
                   extra=len(measured)-len(delays),missed=len(left)),delays


def trial(seed,scene):
    rng=np.random.default_rng(seed)
    white=bool(seed%2)
    team="white" if white else "red"
    bias=rng.normal(size=3)*[5.,5.,.4]
    if scene=="bias": bias[0]=48.*(1 if white else -1)
    observer=GateObserver(team,LENSES,budget=ErrorBudget(),generation=1)
    pose=PoseBuffer(max_gap=.05)
    events={k:[] for k in ("raw","observer")}
    report={k:Counter() for k in events}
    last={"truth":None,"raw":None}
    gt=[]
    published=0.
    # PoseBuffer interpolates real timestamps. Data here are synthetic measurements.
    for j in range(0,83):
        t=.05*j
        if j==0:
            pose.push(0.,np.asarray(true_pose(0.,white,scene=="contact"))+bias)
        for k in (1,2):
            s=t+.025*k
            pose.push(s,np.asarray(true_pose(s,white,scene=="contact"))+bias)
        goal=margin(target(t+.006,scene,white),team)>0 and scene!="stack"
        if last["truth"] is not None and goal!=last["truth"]:
            gt.append((t+.006,"enter" if goal else "leave"))
        last["truth"]=goal
        if scene=="drops" and rng.random()<.24:
            batch=None
        else:
            batch=observe(t,scene,white,pose,rng)
        now=t+.052
        if scene=="drops" and rng.random()<.1: now=t+.17
        now=max(now,published+.005)
        published=now
        diag=observer.ingest(batch,pose,now)
        measured=False
        raw_in=None
        if batch:
            same=[p for p in batch[1]["pieces"] if p["team"]==team and p["kind"]=="rook"]
            if same:
                row=same[0]
                raw_in=margin((row["x"],row["y"]),team)>0
                if last["raw"] is not None and raw_in!=last["raw"]:
                    events["raw"].append((t+.006,"enter" if raw_in else "leave"))
                last["raw"]=raw_in
        if diag["accepted"]:
            for e in diag["events"]:
                if e["team"]==team and e["kind"]=="rook":
                    events["observer"].append((e["confirmed_exposure_s"],e["direction"]))
            for row in diag["tracks"]:
                if row["label"]==(team,"rook") and row["state"] in ("inside","outside"):
                    measured=row["state"]=="inside"
                    break
            else: measured=None
        else: measured=None
        for key,answer in (("raw",raw_in),("observer",measured)):
            report[key].update(frames=1,observable=int(answer is not None),
                       truth_present=int(goal),truth_absent=int(not goal),
                       confirmed_present=int(goal and answer is True),
                       false_present=int(not goal and answer is True))
    for key in events:
        stat,delays=counts(gt,events[key])
        report[key].update(stat)
        yield key,report[key],delays


def experiment(repeats):
    output={}
    for scene in SCENES:
        total={"raw":Counter(),"observer":Counter()}
        delays={k:[] for k in total}
        for j in range(repeats):
            for k,c,d in trial(42800+j,scene):
                total[k]+=c
                delays[k].extend(d)
        for k,s in total.items():
            def rate(num,den):
                return round(100.*s[num]/s[den],3) if s[den] else None
            s.update({key:0 for key in ["frames","truth","events","correct","extra","missed",
                    "observable","truth_present","truth_absent","confirmed_present","false_present"]})
            out=dict(s)
            out.update(precision_pct=rate("correct","events"),recall_pct=rate("correct","truth"),
              availability_pct=rate("observable","frames"),
              present_recall_pct=rate("confirmed_present","truth_present"),
              false_present_pct=rate("false_present","truth_absent"),
              delay_p50_p95_ms=np.percentile(np.array(delays[k])*1000,[50,95]).round(2).tolist()
                      if delays[k] else None)
            output.setdefault(scene,{})[k]=out
        print(scene,[(k,r["correct"],r["extra"],r["missed"],r["false_present_pct"],r["present_recall_pct"])
                      for k,r in output[scene].items()],flush=True)
    return dict(source="synthetic",repeats=repeats,start_seed=42800,settings=SETTINGS,scenes=output,
                warning="Synthetic detector outputs. No real sensors, game physics, gold calls or field score.")


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--repeats",type=int,default=24)
    cmd.add_argument("--out",type=Path,required=True)
    args=cmd.parse_args()
    cv2.setNumThreads(1)
    write(args.out,experiment(args.repeats))
