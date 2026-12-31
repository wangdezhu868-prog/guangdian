"""Single-car V3 CPU policy and closed-loop, wire-level replay. Never opens a UART."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from . import calibration, control
from .perception import MS, Perception, Replay, planner_frame
from .perception.native import Native
from .planner import NATIVE
from .planner.lookup import bank
from .policy import digest, ACTIONS
from .policy.actor import Actor, Options, WEIGHTS


class Runtime:
    """One ordered capture/decision loop per round. Caller provides pose and physical interlock.

    infer uses sensor ns and field x,y mm, yaw clockwise degrees at exposure.
    decide uses the current odometry x,y mm. packet takes angles in radians.
    Create a fresh instance at a stopped re-rack. All timestamps use BOOTTIME on Pi.
    """
    def __init__(self, rig, *, side=0, golden=False, start_ns=0, baseline=False,
                 config=None, enable_host_neutral_dwell=False):
        if type(side) is not int or side not in (0,1) or type(golden) is not bool:
            raise ValueError("invalid side or phase")
        self.side, self.golden, self.baseline = side, golden, baseline
        self.deadline = start_ns + (60 if golden else 120)*10**9
        self.vision = Perception(*rig, start_ns=start_ns)
        self.controller = control.Controller(calibration=config,
                              enable_host_neutral_dwell=enable_host_neutral_dwell)
        self.actor = None if baseline else Actor()
        if not baseline and not golden:
            bank()  # Parse the frozen lookup before the first decision.
        use_gold = golden and not baseline and self.actor.select(None,[True,True],golden=True)==0
        direct = not golden and not baseline and self.actor.controller()==1
        self.native = Native(side,golden,relaxed=use_gold,fast_switch=use_gold,direct_br2=direct)
        self.options = None if golden or baseline else Options(side,self.actor)
        self.latest = None

    @classmethod
    def from_calibration(cls, path, *, start_ns, **kwargs):
        cfg = calibration.load(path)
        if cfg["source"]!="pi":
            raise ValueError("Pi calibration required")
        return cls((cfg["lenses"],cfg["planes"],cfg["centers"]),
                   start_ns=start_ns,config=path,**kwargs)

    def infer(self, images, exposure_ns, pose):
        try:
            return self.vision.infer(images,exposure_ns,pose)
        except Exception:
            self.latest = None
            raise

    def decide(self, now_ns, own_mm):
        self.latest = None
        obs = self.vision.observe(now_ns,own_mm)
        elapsed = now_ns-self.vision.start
        if now_ns>=self.deadline:
            return dict(decision_ns=now_ns,reason="period_over",request=(0.,0.))
        native, pushing, kin, raw = self.native.step(obs,own_mm,elapsed/1e9)
        request = native
        p = self.options
        decisions = len(p.transitions) if p else 0
        tick = max(0,round(elapsed/(150*MS))-1)
        interruption = raw.get("decision_reason") in ("control_timeout","clock_mismatch","pose_timeout","end")
        if interruption and p is not None:
            p.planner.reset()
        if not interruption and p is not None:
            car = (*own_mm,*kin[:4],int(kin[0]>=0))
            request = p.step(tick,car,kin,native,planner_frame(obs),obs["new_cam"],pushing)
        reason = "policy"
        seen = obs["earliest_ns"]
        if seen is None or now_ns-seen>=300*MS:
            reason = "no_fresh_camera"
        elif interruption:
            reason = raw["decision_reason"]
        elif obs["edge"] and kin[0]<0 and request[0]*(1-2*self.side)>0:
            # phase_gate.in_front is a stop veto only. A box is never a ground fix.
            from rival_vision.phase_gate import in_front
            if in_front({"proposal":obs["edge"]}):
                reason = "front_occluded"
        if reason!="policy":
            request = (0.,0.)
        vx,vy = map(float,request)
        if not math.isfinite(vx+vy):
            raise ValueError("nonfinite request")
        group_ns = seen if seen is not None else self.vision.start
        self.latest = (now_ns,group_ns,dict(action="push" if vx or vy else "stop",vx_m_s=vx,vy_m_s=vy))
        bot = self.native.car.sprint if self.golden else self.native.car.regular
        chosen = p.chosen if p and len(p.transitions)>decisions else None
        active = NATIVE if p is None else p.planner.active_skill
        return dict(decision_ns=now_ns,reason=reason,request=(vx,vy),native=tuple(map(float,native)),
                    controller="ppo" if self.golden else "br2" if self.native.direct_br2 else "whole294",
                    native_reason=raw.get("decision_reason"),native_skill=int(bot.skills.exec_skill),
                    proposal=chosen,offered=[] if chosen is None else [a for a,m in zip(ACTIONS,p.transitions[-1][1]) if m],
                    active=active,matched=0 if p is None else p.planner.batch.matched,
                    pushing=bool(pushing if active==NATIVE else p.planner.pushing),
                    inserted=raw["relaxed_inserted"],switch=raw.get("switch_gate"),
                    memory=obs["memory"],opponent_seen_ns=obs["opponent_seen_ns"],
                    timing=obs["timing"])

    def packet(self, *, now_ns, feedback_ns, pose_ns, feedback, yaw_cw, permit=False, stopped=True):
        """No implicit arm or physical write. Recheck every heartbeat, including the period end."""
        latest = self.latest
        if latest is None or now_ns>=self.deadline or now_ns-latest[1]>=300*MS:
            self.latest = None
            return control.ZERO,"expired"
        decision,_,command = latest
        return self.controller.step(command,now_ns=now_ns,decision_ns=decision,feedback_ns=feedback_ns,
                  pose_ns=pose_ns,feedback=feedback,yaw_cw=yaw_cw,heading_cw=self.side*math.pi,
                  permit=permit,stopped=stopped)


def replay(layout, team, golden, baseline, ticks, fixed=False, pursuit=False):
    """Synthetic push with actual CPU inference. No truth is passed to Runtime.

    Each D packet is held for 150 ms with ideal delivery and 10 ms firmware
    samples. Full matches separately randomize the UART and sampling phase.
    """
    from hardware_v3.stop.log import actual_velocity
    from hardware_v3.electronics import gmr
    scene = Replay(layout,team,pursuit=pursuit)
    side = int(team=="white")
    engine = Runtime(scene.rig,side=side,golden=golden,baseline=baseline)
    feedback = control.State(False,0.,0.,0.,(0,0,0),(0,0,0),12.)
    wire = (0,0)
    body = (0.,0.)
    sign = 1-2*side
    trace = []
    first = None

    def move(ms):
        nonlocal body,first
        for _ in range(ms//10):
            body = tuple(gmr.smooth(v,gmr.decode_axis(q)) for v,q in zip(body,wire))
            for _ in range(2):
                scene.step((sign*body[0],-sign*body[1]),5)
                if first is None and scene.goals():
                    first = dict(ns=scene.time_ns,score=scene.score(),goals=scene.goals())
                    if golden:
                        return True
        return False

    unsupported = None
    for _ in range(ticks):
        if move(50):
            break
        try:
            images = scene.frames(scene.pose[:2],scene.time_ns)
        except ValueError as exc:
            if str(exc)!="unsupported camera or car contact" or not trace:
                raise
            unsupported = str(exc)
            break
        start = perf_counter_ns()
        if fixed:
            timing = engine.vision.infer(images,scene.time_ns,scene.pose,ready_ns=scene.time_ns+85*MS)
        else:
            timing = engine.infer(images,scene.time_ns,scene.pose)
        infer = perf_counter_ns()-start
        if move(100):
            break
        t = scene.time_ns
        start = perf_counter_ns()
        row = engine.decide(t,scene.pose[:2])
        frame,status = engine.packet(now_ns=t,feedback_ns=t,pose_ns=t,feedback=feedback,
                            yaw_cw=math.pi*side,permit=True,stopped=False)
        decision = perf_counter_ns()-start
        u,v,_ = actual_velocity(frame)
        wire = (u,v)
        velocity = (sign*u/1000.,-sign*v/1000.)
        age = row["timing"].get("age_ms")
        changed = (status=="ok" and row["active"]!=NATIVE and
                   velocity!=control.translate(*row["native"],side))
        row.update(compute_ms=(infer+decision)/MS,capture=timing,velocity=velocity,
                   exposure_to_frame_ms=None if age is None else age+decision/MS,
                   status=status,score=scene.score(),goals=scene.goals(),pose=scene.pose,
                   different_wire=changed)
        trace.append(row)
    wire = (0,0)
    if not unsupported and not (golden and first):
        move(1000)
    return dict(layout=layout,team=team,phase="gold" if golden else "regular",
                arm="baseline" if baseline else "v3",score=scene.score(),goals=scene.goals(),
                unsupported=unsupported,first=first,changed_ticks=sum(r["different_wire"] for r in trace),
                decisions=[r["proposal"] for r in trace if r["proposal"] is not None],
                hits=max(r["matched"] for r in trace),trace=trace)


def summarize(runs):
    rows = [r for run in runs if run["arm"]=="v3" for r in run["trace"]]
    def latency(key):
        times = [r[key] for r in rows if r[key] is not None]
        if not times:
            return dict(frames=0)
        p50,p95 = np.percentile(times,[50,95])
        return dict(frames=len(times),p50_ms=float(p50),p95_ms=float(p95),
                    over120=sum(t>=120 for t in times))
    pairs = []
    for old,new in zip(runs[::2],runs[1::2]):
        if old["arm"]!="baseline":
            break
        diff = next((i for i,(a,b) in enumerate(zip(old["trace"],new["trace"]))
                     if a["velocity"]!=b["velocity"]),None)
        valid = not old["unsupported"] and not new["unsupported"]
        pairs.append(dict(layout=old["layout"],team=old["team"],first_changed_tick=diff,
                          base=old["score"] if valid else None,v3=new["score"] if valid else None))
    valid = [v for v in pairs if v["base"] is not None]
    return dict(compute=latency("compute_ms"),exposure_to_frame=latency("exposure_to_frame_ms"),
                complete_pairs=len(valid),excluded=len(pairs)-len(valid),
                base_points=sum(v["base"] for v in valid),v3_points=sum(v["v3"] for v in valid),
                different_pairs=sum(v["first_changed_tick"] is not None for v in valid),
                comparisons=pairs)


def benchmark(layouts, team, golden, compare, ticks, fixed=False, pursuit=False):
    runs = [replay(name,seat,golden,old,ticks,fixed,pursuit) for name in layouts
            for seat in (("red","white") if team=="both" else (team,))
            for old in ((True,False) if compare else (False,))]
    return dict(actor=digest(WEIGHTS),pursuit=pursuit,ticks=ticks,clock="fixed_85ms" if fixed else "measured",
                **summarize(runs),runs=runs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--team",choices=("red","white","both"),default="red")
    ap.add_argument("--golden",action="store_true")
    ap.add_argument("--compare",action="store_true")
    ap.add_argument("--pursuit",action="store_true",help="Opponent follows to maintain a front view")
    ap.add_argument("--fixed",action="store_true",help="Paired 85 ms sensor delivery for control attribution")
    ap.add_argument("--layouts",nargs="+",default=["center"])
    ap.add_argument("--ticks",type=int,choices=range(1,41),default=30)
    ap.add_argument("--save",type=Path)
    args = ap.parse_args()
    data = benchmark(args.layouts,args.team,args.golden,args.compare,args.ticks,args.fixed,args.pursuit)
    print({k:v for k,v in data.items() if k!="runs"})
    for r in data["runs"]:
        print({k:v for k,v in r.items() if k!="trace"})
    if args.save:
        args.save.parent.mkdir(parents=True,exist_ok=True)
        with args.save.open("x",encoding="utf8") as out:
            json.dump(data,out,allow_nan=False,separators=(",",":"))


if __name__=="__main__":
    main()
