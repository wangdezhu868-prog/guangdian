"""CPU bridge to the archived whole294 BR2/GRU and camera-only golden PPO.

Only detector observations enter the original camera pipeline. The separate
V3 planner_frame may use held locations, never as re-stamped measurements.
"""
from math import hypot, isfinite
from typing import NamedTuple
from weakref import ref

from . import MS, ROOT, _check

PACK = ROOT/"strategy_v2/results/whole294/mini294_full_lab.zip"
UNKNOWN = (-1.,-1.,0.,0.,99.)


class Output(NamedTuple):
    native: tuple
    native_push: bool
    kin: tuple
    raw: dict


def _filter(skills,own,now,chosen,switch,fresh_head):
    """Follow the existing executor's waypoint, timeout and stall semantics."""
    from strategy_v2.portable.skills import WAYPOINTS
    old,k = skills.exec_skill,skills.exec_phase
    since,x,y = skills.exec_stall
    stalled = now-since>1.35 and hypot(own[0]-x,own[1]-y)<35.
    alive = old>=0 and k<WAYPOINTS and now<skills.exec_meta[1] and not stalled
    if alive:
        # SkillLibraryCPU.execute advances these waypoints *after* arbitration.
        # Also protect the first push tick, not just last tick's contact bit.
        while k<WAYPOINTS and hypot(*(skills.exec_route[k]-own))<34.:
            k += 1
        if k<WAYPOINTS and skills.exec_pphase<5 and k>=skills.exec_pphase:
            return old,False,"protected"
    if (fresh_head and chosen!=old and 0<=chosen<len(skills.best_aff)
            and skills.best_aff[chosen,0]>.5 and alive and not switch):
        return chosen,True,"early_commit"
    return chosen,switch,"native"


class _Switch:
    def __init__(self,bot):
        self.bot = ref(bot)
        self.reason = None

    def __call__(self,car,summary,post,kin,now,chosen,switch):
        bot = self.bot()
        changed = bot.new_cam and bot.tick_count%2==0
        selected,commit,self.reason = _filter(bot.skills,car[:2],now,chosen,switch,changed)
        return selected,commit


class Native:
    """One independent actor per seat. Velocities are raw requests, not actuation.

    The archive helper resolves the repo path independently of cwd, verifies the
    bundle SHA and loads the CPU weights before temporary extraction is removed.
    """
    def __init__(self,side,golden,*,relaxed=True,fast_switch=False,direct_br2=False):
        from rival_vision.closed_loop import PACK as folder, Policy, models
        from strategy_v2.flow_stream import SensorLoop
        from strategy_v2.mini_push import PushSkillLibraryCPU
        from strategy_v2.whole294_live import WholePolicy
        _check(side in (0,1) and all(type(v) is bool for v in (golden,relaxed,fast_switch,direct_br2)),
               "side must be 0/1 and options boolean")
        _check(folder/PACK.name==PACK and PACK.is_file(),"missing whole294 CPU bundle")
        with models() as root:
            self.car = WholePolicy(("red","white")[int(side)],record_only=True,models_root=root)
        self.direct_br2 = direct_br2
        if direct_br2:
            # Exactly the frozen BR2 head that feeds the regulation planner.
            # Remove the forecast veto for the entire period, never mid-push.
            _check(self.car.regular.onnx_single is not None,"missing BR2")
            self.car.regular.action_filter = None
        bot = self.car.sprint
        _check(bot.onnx_single is not None and bot.action_filter is None and
               self.car.setting=="observe","expected record-only golden PPO")
        if relaxed:
            bot.skills = PushSkillLibraryCPU(bot.side)
        self.switch = _Switch(bot) if fast_switch else None
        bot.action_filter = self.switch
        self.loop = SensorLoop(Policy(self.car,timed_gold=True))
        self.reset(golden)

    def reset(self,golden):
        _check(type(golden) is bool,"phase")
        self.golden = golden
        self.loop.reset(golden=golden)
        self.origin = None
        self.previous = -1

    def step(self,obs,own_mm,elapsed_s):
        """Return Output(native, native_push, kin, raw). No simulator side channel."""
        from rival_vision.gold_clock import CameraFix
        from strategy_v2.portable.skills import WAYPOINTS
        t = float(elapsed_s)
        now,start = obs["decision_ns"],obs["start_ns"]
        _check(obs["units"]=="mm" and obs["frame"]=="field" and isfinite(t)
               and (self.origin is None or self.origin==start)
               and 0<=now-start==round(t*1e9) and now>self.previous,"clock or frame mismatch")
        group = obs["time_s"]
        earliest = obs["earliest_ns"]
        new = obs["new_cam"]
        if group is None:
            _check(earliest is None and not new,"missing camera clock")
        else:
            _check(type(earliest) is int and start<=earliest<=now and 0<=group<=t and
                   0<=start+round(group*1e9)-earliest<=35*MS,"invalid camera exposure range")
        kin,sample = UNKNOWN,None
        if obs["opponent_xy"] is not None:
            seen = obs["opponent_seen_ns"]
            age = now-seen
            _check(start<=seen<=now and abs(obs["opponent_age_s"]*1e9-age)<.5,
                   "invalid opponent exposure")
            if age<300*MS:
                xy,velocity = tuple(obs["opponent_xy"]),tuple(obs["opponent_vxy"])
                _check(len(xy)==len(velocity)==2 and all(map(isfinite,(*xy,*velocity))),
                       "invalid opponent observation")
                kin = (*xy,*velocity,age/1e9)
                if obs["opponent_observed"]:
                    _check(new and earliest<=seen<=start+round(group*1e9),"mismatched opponent packet")
                    sample = CameraFix((seen-start)/1e9,xy,velocity,obs["opponent_first"])
        if new:
            _check(now-earliest<300*MS,"expired camera group")
            packet = dict(frame="field",units="mm",pieces=obs["detections"],
                          visible_regions_mm=obs["visible_regions_mm"])
            if self.golden:
                packet["_camera_fix"] = sample
            _check(self.loop.camera(group,packet),"duplicate camera exposure")
            if not self.golden:
                # SensorLoop calls its mandatory tracker mailbox "radar". A
                # completed stereo search can report no fix. Send None through
                # to whole294, never a guessed pose or the previous fix. Only
                # new camera pairs can advance the search clock.
                if sample is None:
                    _check(self.loop._push("radar",group,(None,None)),"duplicate opponent search")
                else:
                    _check(self.loop.radar(sample.time_s,sample.xy,sample.velocity),"duplicate opponent fix")
        self.origin,self.previous = start,now
        _check(self.loop.pose(t,own_mm),"duplicate decision")
        bot = self.car.sprint if self.golden else self.car.regular
        if self.switch:
            self.switch.reason = None
        raw = self.loop.tick(t)
        if not self.golden and "sample_age_s" in raw and self.loop.data["radar"][1][0] is None:
            ages = raw["sample_age_s"]
            ages["opponent_search"] = ages.pop("radar")
        skills = bot.skills
        raw["relaxed_inserted"] = bool(getattr(skills,"inserted",False)) if self.golden else False
        if self.golden and self.switch:
            raw["switch_gate"] = self.switch.reason
        reason = None
        if earliest is None or now-earliest>=300*MS:
            reason = "no_fresh_camera"
        elif not obs["pieces"] and kin==UNKNOWN and not (self.direct_br2 and not self.golden):
            reason = "no_field_observation"
        elif (skills.exec_skill<0 or skills.exec_phase>=WAYPOINTS) and not (
                self.direct_br2 and not self.golden and raw["action"]=="midfield_cruise"):
            reason = "no_waypoint"
        if raw["action"]=="stop" or reason:
            if raw["action"]!="stop":
                raw.update(action="stop",decision_reason=reason,vx_m_s=0.,vy_m_s=0.)
            return Output((0.,0.),False,kin,raw)
        return Output((raw["vx_m_s"],raw["vy_m_s"]),bool(skills.exec_meta[5]>.5),kin,raw)
