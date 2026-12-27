"""Same short-play initial conditions, varying the return servo only. No hardware."""
import argparse
import hashlib
from importlib.metadata import version
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from hardware_v3.electronics.chassis_link import body_velocity,tx
from hardware_v3.stop.log import actual_velocity
from . import short_play as sim
from .release_window import window

ROOT=Path(__file__).parent
ARMS=("skill150","skill40","profile150","profile40","feedforward150","feedforward40")
PARAMS=list(product((.24,.32,.40),(-15,0,15),(.92,1.,1.08),(-4,0,4)))


class ReturnLoop:
    """Fixed yaw, motion along X. Feedback is ideal simulated pose and velocity.

    Ruckig community edition, one axis, second-order constraints. Re-initialize
    from current state and use the velocity after one update. No target motion.
    """
    def __init__(self,name,delay_ms=0,*,max_accel=1.8):
        if name not in ARMS or delay_ms not in (0,40):
            raise ValueError("unknown arm")
        self.delay=delay_ms//5
        self.steps=30 if name.endswith("150") else 8
        self.profile=not name.startswith("skill")
        if max_accel not in (1.,1.8) or (not self.profile and max_accel!=1.8):
            raise ValueError("unsupported profile acceleration")
        self.max_accel=max_accel
        self.feedforward=name.startswith("feedforward")
        if self.profile:
            from ruckig import Ruckig,InputParameter,OutputParameter
            self.otg=Ruckig(1,self.steps*sim.DT)
            self.inp=InputParameter(1)
            self.out=OutputParameter(1)

    def command(self,skills,position,velocity,target,now,budget):
        if not self.profile:
            return sim.request(skills,position,target,now,budget)
        r=self.inp
        r.current_position=[float(position[0])]
        r.current_velocity=[float(velocity[0])]
        r.current_acceleration=[0.]
        r.target_position=[target*.001]
        r.target_velocity=[0.]
        r.target_acceleration=[0.]
        r.max_velocity=[budget-.002]
        r.max_acceleration=[self.max_accel]
        if self.otg.update(r,self.out)<0:
            raise ValueError("trajectory infeasible")
        vx=self.out.new_velocity[0]
        if self.feedforward:
            # WPILib SimpleMotorFeedforward.calculateWithVelocities, expressed
            # in velocity reference units (kS=0, kV=1, kA=tau). No voltage output.
            a=math.exp(-self.steps*sim.DT/.035)
            vx=float(np.clip((vx-a*velocity[0])/(1.-a),-.648,.648))
        u,v,z=actual_velocity(tx(*body_velocity(vx,0.,math.pi,math.pi,budget)))
        if v or z or abs(u)>budget*1000:
            raise ValueError("axis or wheel budget")
        return np.array([-.001*u,0.])


def cases(model,name,budget,delay_ms=0,*,plant=lambda:None,max_accel=1.8):
    speed=window(100)["nominal"]
    cache={}
    for mu,off,scale,angle in PARAMS:
        config=dict(dist_mm=100,mu=mu,error="center",occupied=False,station="forward",
                    variation=(off,scale,angle,speed),budget=budget,early=True)
        # Release angle and velocity have no meaning in the fixed-plate arm.
        key=(mu,off)
        if key not in cache:
            cache[key]=sim.trial(model,**config,release=False,sample_target=plant(),
                                 return_loop=ReturnLoop(name,delay_ms,max_accel=max_accel))
        jump=sim.trial(model,**config,release=True,sample_target=plant(),
                       return_loop=ReturnLoop(name,delay_ms,max_accel=max_accel))
        yield dict(mu=mu,offset_mm=off,scale=scale,deg=angle,fixed=cache[key],release=jump)


def aggregate(rows):
    data=sim.summarize(rows)
    for key in ("fixed","release"):
        values=[r[key]["both_ms"] for r in rows if r[key]["net"]==1 and r[key]["both_ms"] is not None]
        data[key]["median_ms"]=median(values) if values else None
    return data


def validate(archive,reports):
    original=archive["grid"]["100"]["cases"]
    for name,rows in reports.items():
        if len(rows)!=len(PARAMS):
            raise ValueError("incomplete grid")
        for i,(r,ref,params) in enumerate(zip(rows,original,PARAMS,strict=True)):
            fields=("mu","offset_mm","scale","deg")
            if any(tuple(z[k] for k in fields)!=params for z in (r,ref)):
                raise ValueError("unmatched starting cases")
            if name=="skill150" and any(r[k]!=ref[k] for k in ("fixed","release")):
                raise ValueError(f"archive differs at {i}")
            if r["fixed"]["reverse"]!=ref["fixed"]["reverse"]:
                raise ValueError("changed push or reversal decision")


def comparison():
    if version("ruckig")!="0.12.2":
        raise ValueError("study pins ruckig 0.12.2")
    ref=(ROOT/"release_window.json").read_bytes()
    model=sim.field()
    rows={}
    for delay_ms,method in product((0,40),ARMS):
        name=method if not delay_ms else method+"_delay40"
        rows[name]=list(cases(model,method,.65,delay_ms))
        validate(json.loads(ref),rows)
        stats=aggregate(rows[name])
        print(name,[(k,stats[k]["completed"],stats[k]["median_ms"]) for k in ("fixed","release")],
              "paired difference after setup",stats["median_saved_ms_at_150"],flush=True)
    return dict(scope="simulation only, centred and unoccupied, delay on return leg only",
                budget=.65,setup_ms=sim.SETUP_MS,nominal_mm=100,target_mm=750,
                ruckig=version("ruckig"),mujoco=version("mujoco"),
                old_sha256=hashlib.sha256(ref).hexdigest(),counts=dict(fixed_unique_per_arm=9,
                release_unique_per_arm=81),summary={k:aggregate(v) for k,v in rows.items()},cases=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    opt=p.parse_args()
    data=comparison()
    if opt.out:
        with opt.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
