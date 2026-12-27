"""Camera-only crossing experiments. Physics feeds back to the next synthetic image."""
from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hardware_v3.stop.log import check
from . import crossing as c, moving_clock as mc, cross_guard as guard

m = c.m
DX = 475
RELEASE = {"stand":4,"rolling":3,"free":0}


class World(c.Rig):
    def boundary(self,xy,t_s):
        x,y = c.path(self.arm,self.dx,t_s)
        if max(abs(x-xy[0]),abs(y-xy[1]))<=294:
            return "contact"
        if x-xy[0]-self.rig[2]["front"][0]<=165:
            return "camera_depth"
        if not (147<xy[0]<2853 and 147<xy[1]<1853):
            return "wall"


class Rover(mc.ClockMotion):
    def __init__(self,limit,policy_rows,arm,release):
        super().__init__(limit,"ready")
        check(release in RELEASE,"unknown release")
        self.own_rows = policy_rows
        self.gate = guard.Guard(arm)
        self.start = RELEASE[release]
        self.xy = list(c.OWN)
        self.v = np.zeros(2,guard.grip.F)
        self.history = [self.xy.copy()]

    def advance(self,cmd,tick,n=15):
        last = self.applied[-1] if self.applied else (0,0,0)
        new,event = self.gate.decide(self.own_rows[tick],cmd,150*tick,self.v,self.body,last)
        if tick<self.start:
            new = dict(action="stop",vx_m_s=0.,vy_m_s=0.)
            event["action"] = "held"
            self.gate.clear = False
            self.gate.used = None
        receipt,_ = super().advance(new,tick,n)
        receipt.update(guard=event,applied=new,initial_m_s=self.v.tolist())
        self.xy = receipt["odom_mm"].copy()
        points = []
        for field in receipt["field_targets_mm_s"]:
            target=np.asarray(field,dtype=guard.grip.F)*guard.grip.F(.001)
            for _ in range(2):
                self.v=guard.integrate(self.v,target,0)
                self.xy=[q+float(v)*5 for q,v in zip(self.xy,self.v,strict=True)]
                self.history.append(self.xy)
            points.append(self.xy)
        receipt["end_mm"]=self.xy.copy()
        return receipt,points


def record(root,release,rival,arm):
    from .live_shadow import LiveShadow
    from .paired_fix import observe_stack
    world=World(DX,rival)
    clock=[m.BEGIN]
    shadow=LiveShadow(*world.rig,root,team="red",golden=True,timed_gold=True,trace_plan=True,
                      synthetic_clock=lambda:clock[0],run_id="cross-drive")
    bot=shadow.car.sprint
    check(bot.opponent_source=="camera" and bot.onnx_single.sess.get_providers()==["CPUExecutionProvider"],
          "camera-only CPU actor")
    bot.skills=m.PushSkillLibraryCPU(bot.side)
    weights=dict(actor=c.closed_loop.digest(root/"ppo_generalist.onnx"))
    frames=[]
    def factory(limit):
        return Rover(limit,shadow.rows,arm,release)
    with ExitStack() as scope:
        observe_stack(shadow.stack,frames,weights,scope)
        data=m.commit_trace.record(shadow.car,lambda:m.drive(shadow,world,clock,c.TICKS,.30,factory))
    return dict(data,filter_events=None,frame_trace=frames,weights=weights,release=release,arm=arm,rival=rival)


def inspect(data,pixels=False):
    arm,release,rival=data["arm"],data["release"],data["rival"]
    check(data["team"]=="red" and data["end_reason"] in ("horizon","camera_depth") and rival in c.ARMS,"incomplete fixture")
    if pixels:
        c.crossing_judge.verify_frames(World(DX,rival),data,m.BEGIN,m.MS)
    rover=Rover(.30,data["rows"],arm,release)
    events=m.inspect(data,"push",.30,c.TICKS,lambda _:rover)["calls"]
    samples=data["moving_samples"]
    end_ms=(len(rover.history)-1)*5
    if data["end_reason"]=="camera_depth":
        # Replay the first censored 10 ms separately. Its position never reaches
        # the camera, the actor, or the reported progress samples.
        witness=Rover(.30,data["rows"],arm,release)
        for i,s in enumerate(samples):
            extra=int(i==len(samples)-1)
            _,p=witness.advance(s["cmd"],i,len(s["motion"]["sampled_body"])+extra)
        check(World(DX,rival).boundary(p[-1],(end_ms+10)*.001)=="camera_depth" and
              witness.history[:-2]==rover.history,"cutoff mismatch")
    actions={}
    for i,s in enumerate(samples):
        label=s["motion"]["guard"]["action"]
        if label not in ("native","held"):
            actions.setdefault(label,[]).append(150*i)
    # Only the scorer accesses the branch and the opponent's true position.
    relative=[guard.geo.delta(c.path(rival,DX,j*.005),p) for j,p in enumerate(rover.history)]
    def hit(pad):
        return next((5*i for i,(a,b) in enumerate(zip(relative,relative[1:]),1)
                     if guard.geo.crosses(a,b,pad)),None)
    xy={str(ms):[round(y-x,3) for y,x in zip(rover.history[ms//5],c.OWN)]
        for ms in (600,750,900,1050,1200,1500,1800,end_ms) if ms<=end_ms}
    check(hit(294.) is None,"overlap in 5 ms history")
    return dict(end_ms=end_ms,end_reason=data["end_reason"],actions=actions,offset_mm=xy,first_328_ms=hit(328.),first_294_ms=hit(294.),
                fixes_ms=[e["now_ms"] for e in events if e["new_fix"]],
                target_900_mm=data["rows"][6]["policy_execution"]["route_input"]["remaining_mm"][0],
                min_sample_buffer_mm=round(min(max(abs(x),abs(y)) for x,y in relative)-328.,3))


def prefix(a,b):
    check(a["weights"]==b["weights"],"different model")
    for key,n in (("rows",5),("commit_heads",4),("frame_trace",8)):
        check(a[key][:n]==b[key][:n],"history mismatch "+key)
    check(a["moving_samples"][:4]==b["moving_samples"][:4],"different motion before treatment")
    if a["arm"]==b["arm"]:
        check(a["moving_samples"][4]["motion"]==b["moving_samples"][4]["motion"],
              "future rival motion leaked")


def run(dest,generate=False,verify_pixels=False,resume=False):
    check(not resume or generate,"resume is for generation")
    summary=dest/"summary.json"
    if generate:
        check(dest.exists()==resume and not summary.exists(),"expected fresh folder")
    table={}
    with c.closed_loop.models() if generate else nullcontext() as root:
        for release in RELEASE:
            left={}
            for rival in c.ARMS:
                for arm in guard.ARMS:
                    name="_".join((release,rival,arm))
                    path=dest/(name+".json")
                    if generate and not path.exists():
                        d=record(root,release,rival,arm)
                        inspect(d)
                        c.write(path,d,True)
                    raw=path.read_bytes()
                    d=json.loads(raw)
                    check((release,rival,arm)==(d["release"],d["rival"],d["arm"]),"wrong fixture")
                    out=table[name]=inspect(d,verify_pixels or generate)
                    out["sha256"]=sha256(raw).hexdigest()
                    if rival==c.ARMS[0]:
                        left[arm]=d
                    prefix(left[arm],d)
                    prefix(left["native"],d)
                    print(name,out["actions"],out["offset_mm"]["900"],out["offset_mm"][str(out["end_ms"])],
                          out["min_sample_buffer_mm"],out["fixes_ms"],flush=True)
    result=dict(source="synthetic",sent_frames=0,dx=DX,table=table)
    if generate:
        c.write(summary,result,False)
    check(json.loads(summary.read_bytes())==result,"summary changed")
    return result


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--generate",action="store_true")
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--verify-pixels",action="store_true")
    run(**vars(cli.parse_args()))
