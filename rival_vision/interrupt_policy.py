"""Run the board-held-out selector in the offline dual-camera policy only."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from hardware_v3.stop.log import check
from strategy_v2 import mini_commit_learn as ml
from strategy_v2.mini_push import BLITZ,PushSkillLibraryCPU
from . import commit_playback as playback


DIR=ml.c.ROOT/"results/mini_interrupt"


def predict(trees,x):
    if x.shape!=(len(ml.INPUTS),) or not np.isfinite(x).all():
        raise ValueError("invalid observation")
    gains=[0.]
    for a in ml.ACTIONS[1:]:
        total=0.
        for left,right,feature,threshold,value in trees[a]:
            j=0
            for _ in range(7):
                col=feature[j]
                if col<0:
                    break
                j=left[j] if float(x[col])<=threshold[j] else right[j]
            if feature[j]>=0:
                raise ValueError("tree depth")
            total+=value[j]
        gains.append(total/len(trees[a]))
    return ml.ACTIONS[int(np.argmax(gains))],gains


def travel(start,route):
    points=np.concatenate([np.array([start],dtype=np.float32),route])
    d=np.abs(np.diff(points,axis=0)).sum(axis=1,dtype=np.float32)
    return float(np.cumsum(d,dtype=np.float32)[-1])


class Selector:
    """One rule per recording. The proposal streak resets on camera recovery."""
    def __init__(self,model):
        self.model=model
        self.rule=None

    def __call__(self,event,skills,car,now):
        event=dict(event,forced=False)
        if event["denied"] and not event["pushing"]:
            old=travel(car[:2],skills.exec_route[skills.exec_phase:])
            new=travel(car[:2],skills.best_route[BLITZ])
            viable=int(skills.best_aff[skills.exec_skill,0]>.5)
            if self.rule is None:
                x=ml.features(dict(allowed={"now"},pushing=False,now=now,birth=float(skills.exec_meta[0]),
                              expiry=float(skills.exec_meta[1]),current=int(skills.exec_skill),
                              phase=int(skills.exec_phase),pp=int(skills.exec_pphase),incumbent=viable,
                              seen=float(car[6]),remaining=old,replacement=new))
                self.rule,gains=predict(self.model,x)
                event.update(inputs=x.tolist(),gains=gains)
            allowed=ml.audit.eligibility(event["call"],event["count"],False,viable,old,new)
            event.update(forced=self.rule in allowed)
        return dict(event,rule=self.rule)


def compare(root,folder,motion,rig,delay=75.):
    from . import closed_loop as loop
    check(motion["golden"] is True and delay is not None,"golden timed playback only")
    selector=Selector(ml.check(DIR))
    reports=[]
    for arm in ("push","selector"):
        car=loop.WholePolicy(motion["team"],record_only=True,models_root=root)
        bot=car.sprint
        bot.skills=PushSkillLibraryCPU(bot.side)
        with playback.install(bot,"twice" if arm=="selector" else "push",
                              intervention=selector if arm=="selector" else None) as events:
            report=loop.replay(folder,motion,*rig,car,delay,timed_gold=True,trace_plan=True)
        check(bot.action_filter is None and not car.released and report["sent_frames"]==0,"offline only")
        reports.append(report)
    a,b=reports
    check(a["session_sha256"]==b["session_sha256"],"recording changed")
    calls=iter(events)
    rows=[]
    for orig,trial in zip(a["rows"],b["rows"],strict=True):
        x,y=orig.get("policy_execution"),trial.get("policy_execution")
        if not x and not y:
            continue
        check(x and y and orig["decision_ns"]==trial["decision_ns"],"different control clocks")
        check(all(x["plan"][k]==y["plan"][k] for k in ("now_s","car_v2","tracks","summary","opp_kin")),
              "changed inputs")
        e=next(calls)
        check((y["forward"] is not None)==e["forward"] and
              (e["native"] or e["forced"])==y["execute"]["switch"],"wrong action dispatch")
        if e["forced"]:
            check(y["execute"]["active_skill"]==BLITZ,"failed interruption")
        rows.append(dict(now_s=y["plan"]["now_s"],event=e,
                         active=[x["execute"]["active_skill"],y["execute"]["active_skill"]],
                         request=[orig["request_m_s"],trial["request_m_s"]]))
    check(next(calls,None) is None and rows,"incomplete filter log")
    return dict(source=a["source"],session=a["session_sha256"],team=motion["team"],sent_frames=0,
                rule=selector.rule,forced=[r["now_s"] for r in rows if r["event"]["forced"]],
                changed={k:sum(r[k][0]!=r[k][1] for r in rows) for k in ("active","request")},rows=rows)


def demo(root,team):
    from . import closed_loop as loop
    from .paired_fix import board_scene
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        motion,*rig=loop.synthetic(folder)
        folder,motion,_=board_scene(folder,motion,rig)
        return compare(root,folder,dict(motion,team=team,golden=True),rig)


if __name__=="__main__":
    import cv2
    from . import closed_loop as loop
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1)
    with loop.models() as root:
        data=[demo(root,t) for t in ("red","white")]
    for r in data:
        print(r["team"],r["rule"],r["forced"],r["changed"])
    if args.out:
        ml.write(args.out,data)
