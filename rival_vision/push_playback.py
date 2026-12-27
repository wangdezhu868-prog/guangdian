"""Compare the opt-in push policy with the archived model on identical prerecorded inputs."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import cv2
from hardware_v3.stop.log import check
from strategy_v2.mini_push import PushSkillLibraryCPU,improves
from . import closed_loop as loop
from .paired_fix import board_scene


def command(root,team,folder,motion,rig,enabled):
    car=loop.WholePolicy(team,record_only=True,models_root=root)
    if enabled:
        car.sprint.skills=PushSkillLibraryCPU(car.sprint.side)
    return loop.replay(folder,dict(motion,team=team,golden=True),*rig,car,75.,
                       timed_gold=True,trace_plan=True)


def pair(base,trial):
    for k in ("team","source","session_sha256","decisions","fixes"):
        check(base[k]==trial[k],"changed input "+k)
    check(base["sent_frames"]==trial["sent_frames"]==0,"not a dry replay")
    data=[]
    for a,b in zip(base["rows"],trial["rows"],strict=True):
        check(a["decision_ns"]==b["decision_ns"],"decision clock changed")
        x,y=a.get("policy_execution"),b.get("policy_execution")
        if not x and not y:
            check(a["request_m_s"]==b["request_m_s"],"different idle request")
            continue
        check(x and y,"unpaired strategy call")
        p,q=x["plan"],y["plan"]
        check(all(p[k]==q[k] for k in ("now_s","car_v2","opp_kin","tracks","summary")),
              "camera, rival or chess input changed")
        left,right=p["evaluated"],q["evaluated"]
        change=left!=right
        if change:
            check(right is not None and (left is None or improves(right["score"],left["score"])),
                  "supplement displaced a better route")
        def describe(row,ex):
            return dict(forward=ex["forward"]["skill"] if ex["forward"] else None,
                        proposal=ex["execute"]["proposed_skill"],active=ex["execute"]["active_skill"],
                        request=row["request_m_s"],feasible=ex["plan"]["evaluated"] is not None)
        data.append(dict(tick_ns=a["decision_ns"],inserted=change,
                         baseline=describe(a,x),push=describe(b,y)))
    check(len(data)==base["policy_usage"]["calls"]==trial["policy_usage"]["calls"]>0,
          "missing strategy calls")
    changed={k:sum(d["baseline"][k]!=d["push"][k] for d in data)
             for k in ("forward","proposal","active","request","feasible")}
    return dict(source=base["source"],session_sha256=base["session_sha256"],team=base["team"],
                sent_frames=0,calls=len(data),inserted=sum(d["inserted"] for d in data),
                changes=changed,rows=data)


def run(root,team):
    with TemporaryDirectory() as temp:
        folder=Path(temp)
        motion,*rig=loop.synthetic(folder)
        folder,motion,_=board_scene(folder,motion,rig)
        return pair(*(command(root,team,folder,motion,rig,v) for v in (False,True)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--models",type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1)
    with loop.models(args.models) as root:
        reports=[run(root,t) for t in ("red","white")]
    for r in reports:
        print(r["team"],r["calls"],r["inserted"],r["changes"])
    if args.out:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(reports,f,indent=2,allow_nan=False)
            f.write("\n")
