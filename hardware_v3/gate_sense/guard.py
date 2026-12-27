"""Read-only side channel for NearStack and differential lead diagnostics."""
from __future__ import annotations
from collections import deque
import math
from time import perf_counter
from pathlib import Path
import argparse
import cv2
import numpy as np
from hardware_v3.field.d54 import Pair
from hardware_v3.field.session import read,write
from hardware_v3.rival.tracker import PoseBuffer
from .observer import GateObserver,ErrorBudget
from .line_lock import inspect
from .parallax import assess


class GuardAudit:
    """Attach to one existing CameraStack or NearStack per round, without a second detector."""
    def __init__(self,team,stack,centers_xyz,*,budget=ErrorBudget()):
        self.stack=stack
        self.centers=centers_xyz
        if (set(stack.maps)!=set(centers_xyz) or any(np.shape(v)!=(3,) or
                not np.isfinite(v).all() or not 150.<v[2]<=300. or
                max(abs(v[0]),abs(v[1]))>150. for v in centers_xyz.values())):
            raise ValueError("all measured optical centers required, forward/right/up in mm")
        self.team=team
        self.observer=GateObserver(team,{k:v[:2] for k,v in centers_xyz.items()},
                                   budget=budget,generation=stack.generation)
        self.history={}

    def reset(self):
        """Call immediately after stack.reset(). Clear all score and motion evidence."""
        self.observer.reset(generation=self.stack.generation)
        self.history.clear()

    def observe(self,frames,batch,pose_at,clock,*,rival_at=None):
        """The clock must be a callback on the same local round clock as both exposures."""
        if batch is None: return self.observer.ingest(None,pose_at,clock())
        generation,packet,_,times=batch
        if generation!=self.stack.generation or generation!=self.observer.generation:
            return self.observer._reject("round_generation",clock())
        if not set(times)<=set(frames) or not set(times)<=set(self.centers):
            return self.observer._reject("camera_binding",clock())
        regions=dict(zip(packet["views"],packet["visible_regions_mm"]))
        lines={}
        for name,t in times.items():
            if frames[name][0]!=t or not math.isfinite(t):
                return self.observer._reject("camera_time",clock())
            pose=pose_at(t)
            if pose is None or np.shape(pose)!=(3,) or not np.isfinite(pose).all():
                return self.observer._reject("unbracketed_pose",clock())
            cal=self.stack.maps[name]
            poly=np.asarray([cal.to_field(p,pose) for p in cal.target_polygon])
            if name not in regions or not np.allclose(poly,regions[name],atol=.15,rtol=0.):
                return self.observer._reject("pose_changed_since_projection",clock())
            depth=pose[0] if self.team=="red" else 3000.-pose[0]
            # A separate consistency check. No shift is fed back to navigation.
            if name in ("front","rear") and 650.<=depth<=950. and abs(pose[1]-1000.)<=170.:
                ref=inspect(frames[name][1],cal,self.centers[name],pose,self.team)
                if ref is not None: lines[name]=ref
        if any(v["suspect_pose"] for v in lines.values()):
            self.history.clear()
            return dict(self.observer._reject("field_line_disagreement",clock()),lines=lines)
        observation=self.observer.ingest(batch,pose_at,clock(),rival_at=rival_at)
        if not observation["accepted"]: return observation
        live=set()
        for row in observation["tracks"]:
            if row["state"]!="inside": continue
            key=(row["track"],row["view"])
            live.add(key)
            q=self.history.setdefault(key,deque(maxlen=160))
            # Cache the *same* exposure pose. A high-rate odometry buffer may
            # roll over in <2 s during the return sweep.
            saved=pose_at(row["time_s"])
            if saved is None:
                self.history.pop(key,None)
                continue
            q.append(dict(row,pose_at_exposure=list(saved)))
            while q[-1]["time_s"]-q[0]["time_s"]>3.5: q.popleft()
            table={r["time_s"]:r["pose_at_exposure"] for r in q}
            row["height_check"]=assess(list(q),table.get,self.centers,observation["now_s"])
        self.history={k:v for k,v in self.history.items() if k in live}
        # Separate field position, optional parallax and a physically unverifiable
        # official score. Unknown support is never converted into confirmed points.
        raised=any(v.get("height_check",{}).get("status")=="raised_veto" for v in observation["tracks"])
        if raised: observation["lead_status"]="recheck_possible_stack"
        observation.update(lines=lines,raised_veto=raised,confirmed_score=None)
        ready=clock()
        oldest=min(times.values())
        if ready<observation["now_s"] or ready-oldest>=.15:
            return self.observer._reject("expired_during_checks",ready)
        observation["ready_s"]=ready
        observation["oldest_exposure_s"]=oldest
        return observation


def challenge(diag,now,lead_probability,behind_probability):
    """A model diagnostic only. Do not convert probability differences to points."""
    if not all(math.isfinite(x) and 0<=x<=1 for x in (lead_probability,behind_probability)):
        raise ValueError("need probabilities")
    if (not diag.get("accepted") or not 0<=now-diag.get("oldest_exposure_s",diag["time_s"])<.15
           or now<diag.get("ready_s",diag["now_s"])):
        return dict(status="insufficient_or_expired",lead=None)
    reason=diag["lead_status"]
    if lead_probability>behind_probability and reason=="recheck_recent_exit":
        status="positive_forecast_after_observed_departure"
    elif reason=="recheck_possible_stack":
        status=reason
    else:
        status="no_independent_lead_confirmation"
    return dict(status=status,lead=None,model_difference=float(lead_probability-behind_probability))


def replay(folder,lenses,planes,centers,poses,team):
    """Replay a real D54 session, modelling inference service time on this CPU."""
    pair=Pair(folder,lenses,planes)
    stack=pair.stack(centers["front"])
    audit=GuardAudit(team,stack,centers)
    data=read(poses)
    if (data["origin_ns"]!=pair.index["origin_ns"] or data["clock"]!=pair.index["clock"] or
            data["source"]!="pi"):
        raise ValueError("use the same local exposure clock and real pose log")
    samples=data["poses"]
    if not samples: raise ValueError("missing pose history")
    pose_at=PoseBuffer()
    i=0
    completed=0.
    output=[]
    for views,ready in pair.frames():
        # Offline replay. Only use poses that were already available by service start.
        start=max(ready,completed)
        while i<len(samples) and samples[i][0]<=start:
            t,x,y,yaw=samples[i]
            if not pose_at.push(t,(x,y,yaw)): raise ValueError("pose clock")
            i+=1
        begin=perf_counter()
        clock=lambda:start+perf_counter()-begin
        batch=stack.infer(views,pose_at)
        diag=audit.observe(views,batch,pose_at,clock)
        completed=clock()
        output.append(diag)
    return dict(source="pi_replay",clock="local CPU inference time added to saved copy readiness",
                frames=output,rejects=dict(audit.observer.diagnostics))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("folder","lenses","planes","centers","poses"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--team",required=True,choices=("red","white"))
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    cv2.setNumThreads(1)
    write(args.out,replay(args.folder,args.lenses,args.planes,read(args.centers),args.poses,args.team))
