"""Offline, one-segment admission experiment for the red scout. No world or future inputs."""
import math
import numpy as np
from hardware_v3.electronics import gmr
from hardware_v3.electronics.chassis_link import body_velocity
from hardware_v3.stop.log import check
from strategy_v2 import mini_corridor as geo, mini_grip_ref as grip
from . import route_evidence as route

ARMS = ("native","wait","tap","renew")
DR = np.asarray(grip.PROFILES["fixed"],dtype=grip.F)
BASIS = grip.basis(0)


def integrate(v,target,mode):
    force = grip.force(0,v,grip._speed_cap(target,DR),DR,mode)
    return v + grip.DT*(force/grip.MASS)


def stop_margin(own_x,op_x,v,body,last,direct,budget=.30):
    """Smallest longitudinal buffer for a pass or transverse reversal at constant X.

    Replay one sample of transport delay, 150 ms drive, clear, then keep the
    entire resting footprint. Require separation even if the Y paths intersect.
    """
    raw = body_velocity(*direct,0.,0.,budget)
    pulse = [round(q*1000) for q in raw[:2]]
    speed = np.asarray(v,dtype=grip.F).copy()
    smooth = np.asarray(body,dtype=grip.F).copy()
    x = own_x
    worst = op_x-x-328.
    for j in range(120):
        command = last if j==0 else pulse if j<=15 else (0,0)
        for axis in (0,1):
            smooth[axis] = gmr.smooth(smooth[axis], gmr.decode_axis(command[axis]))
        for _ in range(2):
            speed = integrate(speed,smooth*BASIS,5)
            x += float(speed[0])*5
            worst = min(worst,op_x-x-328.)
    check(float(np.linalg.norm(speed))<.005,"stop horizon exhausted")
    return float(worst)


class Guard:
    def __init__(self,arm,budget=.30):
        check(budget in (.30,.65),"invalid wheel limit")
        self.budget=budget
        check(arm in ARMS,"unknown action arm")
        self.arm = arm
        self.fix = self.used = None
        self.clear = False

    def decide(self,row,cmd,now,v,body,last):
        ex = row["policy_execution"]
        event = dict(action="native",eligible=False,age_ms=None,margin_mm=None)
        choice = None
        if ex is not None:
            fresh = row["policy_use"]["fix"] is not None
            if fresh:
                self.fix = row["observation"]["fix"]
                check(self.fix is not None,"fix not consumed")
            if self.fix is not None:
                stamp = round(1000*self.fix["time_s"])
                age = event["age_ms"] = now-stamp
                if (not fresh and 100 < age <= 450 and stamp!=self.used
                        and ex["execute"]["active_skill"]==8 and cmd["action"] not in ("stop","hold_goal")):
                    car,kin = route.inputs(ex,0)
                    turn = route.locked_route(ex,0,car,kin,
                                request=[cmd["vx_m_s"],cmd["vy_m_s"]])
                    if turn and turn["local_detour"] and turn["request_matches_local"]:
                        choice = self.candidate(turn,car,age,v,body,last,event)
        # At most one extra decision, with a fresh admissibility check. Explicit
        # zero after a tap or failed renewal, even if native steer would continue.
        if choice is not None and self.arm!="native" and (not self.clear or self.arm=="renew"):
            self.clear = True
            if self.arm!="renew" or age+150>450:
                self.used = stamp
            if self.arm!="wait":
                event["action"] = "advance"
                return dict(cmd,vx_m_s=choice[0],vy_m_s=choice[1]),event
            event["action"] = "wait"
        elif self.clear:
            self.clear = False
            event["action"] = "clear"
        else:
            return cmd,event
        return dict(action="stop",vx_m_s=0.,vy_m_s=0.),event

    def candidate(self,turn,car,age,v,body,last,event):
        # Restricted to the active +X waypoint and an observed transverse pass.
        dx,dy = geo.delta(turn["target_mm"],car[:2])
        vx,vy = velocity = self.fix["velocity"]
        op = self.fix["xy"]
        if (dx<=0 or abs(dy)>=dx or abs(vy)<=abs(vx) or (op[1]-car[1])*vy<=0
                or not math.isfinite(vx) or not math.isfinite(vy)):
            return None
        if (not np.isfinite([*v,*body,*last]).all() or math.hypot(*v)>self.budget+1e-6
                or math.hypot(*body)>self.budget+1e-6 or math.hypot(*last[:2])>1000*self.budget+1e-6):
            return None
        # Use the committed scout segment's own direct controller, including
        # its near-waypoint speed law. No edit to the actor's live route.
        scout=route.SkillLibraryCPU(0)
        scout.exec_skill,scout.exec_phase,scout.exec_pphase=8,0,5
        scout.exec_route[:]=turn["target_mm"]
        scout.exec_meta[1]=1.
        direct=[round(float(u),5) for u in scout.execute(car,[-1.,-1.,0.,0.,99.],0.,8,False)]
        speed=1000*math.hypot(*direct)
        if not speed:
            return None
        tau=min(.28,math.hypot(dx,dy)/speed)
        cond=geo.decisions(car[:2],op,velocity,[1000*x for x in direct],tau,age*.001)
        if not cond["relative"]:
            return None
        # Also check a negative longitudinal component continuing through the dwell.
        conservative_x=op[0]+min(0.,vx)*(age*.001+1.2)
        margin=stop_margin(car[0],conservative_x,v,body,last,direct,self.budget)
        event["margin_mm"]=round(margin,4)
        event["eligible"]=margin>0
        return direct if margin>0 else None
