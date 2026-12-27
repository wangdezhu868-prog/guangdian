"""What changes after a committed route starts moving? Conditional approach only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import unpack
import numpy as np

from hardware_v3.electronics.chassis_link import body_velocity,tx
from hardware_v3.electronics.gmr import decode_axis,smooth
from strategy_v2.mini_push import PushSkillLibraryCPU

SOURCE=Path(__file__).resolve().parents[1]/"rival_vision/results/consumption/twice_white.json"
START=.75


def request(v,limit):
    # Zero heading. Body left is opposite field Y, the sign is restored for integration.
    f,l,w=unpack(">hhh",tx(*body_velocity(*v,0.,0.,limit))[3:9])
    if w:
        raise ValueError("rotation outside fixture")
    return [f,-l]


def pose_trace(plan,limit,delay,cruise):
    """Restart from a specified kinematic state with the recorded route in force.
    Do not call the perception stack again or replay later camera data at a new pose.
    """
    if delay not in (10,40,160) or limit not in (.30,.65) or type(cruise) is not bool:
        raise ValueError("unsupported fixture")
    state=plan["after"]
    lib=PushSkillLibraryCPU(1)
    lib.exec_skill=state["skill"]
    lib.exec_phase=state["phase"]
    lib.exec_pphase=state["push_phase"]
    lib.exec_meta[:]=state["meta"]
    lib.exec_stall[:]=state["stall"]
    lib.exec_route[:]=state["route_mm"]
    if lib.exec_phase!=0 or lib.exec_pphase!=3 or lib.exec_skill not in (0,10):
        raise ValueError("unexpected observed route")
    # Two initial conditions. A stationary robot with zero target, or an
    # established straight-line approach at the same quantized budget.
    car=np.asarray(plan["car_v2"],np.float32)
    xy=car[:2].astype(float)
    kin=np.asarray(plan["opp_kin"],np.float32)
    prev=request([0.,.65],limit) if cruise else [0,0]
    target=np.asarray([decode_axis(x) for x in prev],np.float32)
    velocity=target.astype(float)
    commands=[]
    history=[]
    result="horizon"
    age=float(kin[4])
    for tick in range(41):
        ms=tick*150
        now=START+ms/1000.
        car[:2]=xy
        kin[4]=age+ms/1000.
        if now>=lib.exec_meta[1] or (now-lib.exec_stall[0]>1.35 and
                math.dist(xy,lib.exec_stall[1:3])<35.):
            result="timeout_or_stall"
            break
        speed=lib.execute(car,kin,now,lib.exec_skill,False)
        cmd=request(speed,limit)
        commands.append(cmd)
        history.append(dict(ms=ms,phase=int(lib.exec_phase),xy=xy.tolist(),request=cmd))
        if lib.exec_phase>=3:
            result="push_ready"
            break
        if tick==40:
            break
        for k in range(30):
            t=ms+5*k
            if k%2==0:
                i=(t-delay)//150
                u=commands[i] if i>=0 else prev
                for j in range(2):
                    target[j]=smooth(target[j],decode_axis(u[j]))
            err=target-velocity
            velocity+=.005*min(1./.035,1.8/max(math.hypot(*err),1.e-8))*err
            xy+=velocity*5.
            if not (147.<xy[0]<2853. and 147.<xy[1]<1853.):
                raise ValueError("left free-space fixture")
    return dict(reason=result,arrival_ms=history[-1]["ms"] if result=="push_ready" else None,trace=history)


def study(path=SOURCE):
    raw=path.read_bytes()
    source=json.loads(raw)
    plans={}
    for arm in ("push","twice"):
        report=source["arms"][arm]
        if report["team"]!="white" or report["source"]!="synthetic" or report["sent_frames"]:
            raise ValueError("not the offline white fixture")
        rows=[x for x in report["rows"] if x.get("policy_execution") and
              x["policy_execution"]["plan"]["now_s"]==START]
        row,=rows
        plans[arm]=row["policy_execution"]["plan"]
        if row["request_m_s"]!=[0.,.65] or plans[arm]["after"]["skill"]!=(0 if arm=="push" else 10):
            raise ValueError("changed initial command or commitment")
    if any(plans["push"][k]!=plans["twice"][k] for k in ("car_v2","opp_kin","before")):
        raise ValueError("unmatched initial state")
    trials=[]
    for limit in (.30,.65):
        for delay in (10,40,160):
            for cruise in (False,True):
                a,b=(pose_trace(plans[arm],limit,delay,cruise) for arm in ("push","twice"))
                first=None
                for x,y in zip(a["trace"],b["trace"]):
                    if x["xy"]!=y["xy"]:
                        raise ValueError("state diverged before first change")
                    if x["request"]!=y["request"]:
                        first=x["ms"]
                        break
                trials.append(dict(limit=limit,delay=delay,cruise=cruise,first_ms=first,push=a,twice=b))
    return dict(source_sha256=sha256(raw).hexdigest(),start_s=START,trials=trials)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    z=study()
    if args.save:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(z,f,allow_nan=False,indent=2)
            f.write("\n")
    elif z!=json.loads(args.out.read_text(encoding="utf8")):
        raise ValueError("motion archive differs")
    for t in z["trials"]:
        print(t["limit"],t["delay"],t["cruise"],t["first_ms"],
              *[t[a]["arrival_ms"] if t[a]["arrival_ms"] is not None else t[a]["reason"] for a in ("push","twice")])
