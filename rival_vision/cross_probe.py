"""Close the synthetic two-camera loop with optional intermediate front tracking and a no-fix brake."""
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hardware_v3.stop.log import check
from . import cross_drive as d
from .front_probe import FrontProbe,offsets,history
from .paired_fix import observe_stack

c,m,guard=d.c,d.m,d.guard
# Number of intermediate exposures and how to treat a missing opponent.
ARMS={"native":(0,"free"),"wait":(0,"initial"),"early":(0,"candidate"),
      "once":(1,"free"),"burst":(2,"free"),"watch":(2,"stale"),
      "back":(0,"reverse"),"recover":(2,"reverse")}
MODES={"fixed":0,"weak":guard.grip.MODES.index("brake_all")}
ROOT=Path(__file__).resolve().parent/"results/cross_probe"
THRESHOLD=.45


@lru_cache(maxsize=1)
def rig():
    with TemporaryDirectory() as tmp:
        return c.closed_loop.synthetic(Path(tmp))[1:]


class Fixture(d.World):
    def __init__(self,seed,dx,rival):
        self.dx,self.arm,self.seed=dx,rival,seed
        self.rig=rig()
        self.rear=c.scene(726166,target=False,pose=(310.,0.,0.))[0]

    def boundary(self,xy,t_s):
        if self.arm=="absent":
            return None if 147<xy[0]<2853 and 147<xy[1]<1853 else "wall"
        return super().boundary(xy,t_s)

    def frames(self,xy,t_s):
        return dict(front=self.front(xy,t_s)[0],rear=self.rear.copy())

    def front(self,xy,time_s):
        if self.arm=="absent":
            return c.scene(self.seed,target=False,pose=(310.,0.,0.))
        x,y=c.path(self.arm,self.dx,time_s)
        fx,fy,_=self.rig[2]["front"]
        return c.scene(self.seed,target=True,pose=(x-xy[0]-fx,y-xy[1]-fy,0.))


class Brake:
    """No trajectory, rival identity, visual ground truth or future samples."""
    def __init__(self,style):
        check(style in {s for _,s in ARMS.values()},"unknown brake")
        self.style=style
        self.last=None
        self.retreated=0
        self.aborted=False

    def decide(self,now,row,cmd,state,rear):
        current=(row["policy_use"] or {}).get("fix")
        if current is not None:
            self.last=round((current["exposure_ns"]-m.BEGIN)/m.MS)
            check(0<=self.last<=now,"future opponent")
        age=now-self.last if self.last is not None else None
        single=state is not None and state["hits"]==1 and state["last_ns"]==(now-100)*m.MS
        why="native"
        if self.style!="free":
            if self.last is None and now>=600:
                why="no_fix"
            elif self.style=="candidate" and self.last is None and single:
                why="candidate"
            elif self.style in ("stale","reverse") and age is not None and age>=450:
                why="stale"
        event=dict(action=why,age_ms=age,candidate=bool(single))
        if why!="native":
            # Active sensing ablation only. Rear space is empty in this synthetic
            # fixture. An unobserved rear obstacle is not ruled out on a real car.
            if self.style=="reverse" and self.retreated<4 and not self.aborted:
                plan=row["policy_execution"]
                obs=row["observation"]
                self.aborted=bool(rear or not plan or not obs or obs["pieces"] or
                                  plan["route_input"]["car_v2"][0]<340.)
                if not self.aborted:
                    self.retreated+=1
                    event["action"]="back"
                    return dict(action="active_recon_raid",vx_m_s=-.298,vy_m_s=0.),event
            return dict(action="stop",vx_m_s=0.,vy_m_s=0.),event
        return cmd,event


class Vehicle(d.mc.ClockMotion):
    def __init__(self,rows,paired,arm,mode):
        super().__init__(.30,"ready")
        self.observed=rows
        self.paired=paired
        self.mode=MODES[mode]
        self.brake=Brake(ARMS[arm][1])
        self.xy=list(c.OWN)
        self.v=np.zeros(2,guard.grip.F)
        self.history=[self.xy.copy()]
        self.speeds=[0.]

    def advance(self,cmd,tick,n=15):
        state=self.paired[tick-1]["state"] if tick else None
        rear=tick and any(q["camera"]=="rear" for q in self.paired[tick-1]["detections"])
        new,event=self.brake.decide(tick*150,self.observed[tick],cmd,state,rear)
        receipt,_=super().advance(new,tick,n)
        receipt.update(guard=event,applied=new,initial_m_s=self.v.tolist())
        self.xy=receipt["odom_mm"].copy()
        points=[]
        for field in receipt["field_targets_mm_s"]:
            target=np.asarray(field,dtype=guard.grip.F)*guard.grip.F(.001)
            for _ in range(2):
                self.v=guard.integrate(self.v,target,self.mode)
                self.xy=[x+float(v)*5 for x,v in zip(self.xy,self.v,strict=True)]
                self.history.append(self.xy)
                self.speeds.append(float(np.linalg.norm(self.v)))
            points.append(self.xy)
        receipt["end_mm"]=self.xy.copy()
        return receipt,points


def record(root,seed,dx,rival,arm,mode):
    from .live_shadow import LiveShadow
    world=Fixture(seed,dx,rival)
    clock=[m.BEGIN]
    shadow=LiveShadow(*world.rig,root,team="red",golden=True,timed_gold=True,trace_plan=True,
                      synthetic_clock=lambda:clock[0],run_id="cross-probe")
    bot=shadow.car.sprint
    check(bot.opponent_source=="camera" and bot.onnx_single.sess.get_providers()==["CPUExecutionProvider"]
          and shadow.stack.detector.threshold==THRESHOLD,"different inference setup")
    bot.skills=m.PushSkillLibraryCPU(bot.side)
    weights=dict(actor=c.closed_loop.digest(root/"ppo_generalist.onnx"))
    frame_trace,paired,extra=[],[],[]
    vehicle=Vehicle(shadow.rows,paired,arm,mode)
    probe=FrontProbe(shadow.stack,shadow.maps)
    standard=world.frames
    def images(xy,t):
        # Render only earlier exposures, with their own odometry. They become
        # available *after* this decision and before the next chess pair.
        base=round(t*1000)-50
        for ts,ready in offsets(ARMS[arm][0],base):
            pose=(*vehicle.history[ts//5],0.)
            raw=world.front(pose,ts/1000)[0]
            extra.append(probe.consume(raw,ts/1000,ready/1000,lambda s:pose if s==ts/1000 else None))
        return standard(xy,t)
    publish=shadow.stack.publish
    def capture(staged,batch,at,now):
        fix=publish(staged,batch,at,now)
        paired.append(dict(detections=batch[2],state=history(shadow.stack.tracker)))
        return fix
    with ExitStack() as scope:
        scope.enter_context(m.override(world,"frames",images))
        scope.enter_context(m.override(shadow.stack,"publish",capture))
        observe_stack(shadow.stack,frame_trace,weights,scope)
        data=m.commit_trace.record(shadow.car,lambda:m.drive(shadow,world,clock,c.TICKS,.30,lambda _:vehicle))
    return dict(data,filter_events=None,frame_trace=frame_trace,weights=weights,paired=paired,extra=extra,
                seed=seed,dx=dx,rival=rival,arm=arm,mode=mode)


def replay(data):
    """Rebuild all sensor-dependent choices and wheel/pose traces from requests."""
    samples=data["moving_samples"]
    world=Fixture(data["seed"],data["dx"],data["rival"])
    check(data["team"]=="red" and data["end_reason"] in ("horizon","camera_depth","contact","wall")
          and len(data["paired"])==len(samples)-1,"incomplete replay")
    def vehicle():
        return Vehicle(data["rows"],data["paired"],data["arm"],data["mode"])
    car=vehicle()
    calls=m.inspect(data,"push",.30,c.TICKS,lambda _:car)["calls"]
    for i,p in enumerate(car.history[2::2],1):
        check(world.boundary(p,i/100) is None,"uncensored boundary")
    if data["end_reason"]!="horizon":
        witness=vehicle()
        for i,s in enumerate(samples):
            _,p=witness.advance(s["cmd"],i,len(s["motion"]["sampled_body"])+int(i==len(samples)-1))
        check(witness.history[:-2]==car.history and
              world.boundary(p[-1],(len(car.history)+1)/200)==data["end_reason"],"bad cutoff")
    return world,car,calls
