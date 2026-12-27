"""Causal adapter for an isolated push. Native camera belief continues in the background."""
from contextlib import contextmanager

import numpy as np

from hardware_v3.stop.log import check
from strategy_v2.mind_camera import MultiBelief
from strategy_v2.portable_runtime import TEAM
from . import push_memory as pm, push_follow as pf, push_consensus as pc, push_routes
from .policy_trace import override


ARMS = ("stock", "xy", "cohort")


def refresh(prior, labels, packet, seen):
    """Only a *matching visual observation* can refresh a known disk's last-seen time."""
    hits = packet["pieces"]
    r,c = pm.assign(prior,pm.points(hits))
    renewed = []
    for i,j in zip(r,c):
        if all(hits[j][k] == labels[i][k] != "unknown" for k in ("team","kind")):
            seen[i] = packet["ms"]
            renewed.append(int(i))
    return renewed


def cohort(car, positions, age_ms, dt, regions, state):
    # Reuse original expected values, confidences, coverage and summary. An empty
    # input table prevents duplicates from the independent native estimator.
    state.tracks[:,4] = -1.
    state.tracks[:,5] = 0.
    state.misses.fill(0)
    state.regions = regions
    check(len(positions)<=32 and all(0 < t <= 4000 for t in age_ms), "age outside isolated push")
    detections = [(h["x"],h["y"],TEAM[h["team"]],pf.VALUES.get(h["kind"],0),age*.001)
                  for h,age in zip(positions,age_ms,strict=True)]
    return state.update(car,detections,True,dt_control=dt)


class Fusion:
    """Called after sensor publication and before opponent modelling, search and the GRU."""
    def __init__(self,arm):
        check(arm in ARMS, "unknown arm")
        self.arm = arm
        self.memory = pm.PushMemory()
        self.follow = pf.Follow(physical=False)
        self.last_seen = None
        self.lost = False
        self.pending = self.now = None
        self.events = []
        self.derived = MultiBelief(0)

    def observe(self, packet, pose):
        check(self.pending is None and len(pose)==2 and np.isfinite(pose).all(), "unpaired exposure")
        self.pending = packet,list(pose)

    def adapt(self, car, native, dt):
        check(self.pending is not None and self.now is not None, "missing observation or decision")
        packet,start = self.pending
        self.pending = None
        t = packet["ms"]
        check(t==50+150*len(self.events) and self.now==t+100, "out-of-order measurement")
        row = dict(**packet,start=start,end=car[:2].tolist(),decision=self.now)
        full,_ = self.memory.update(row)
        visible = self.follow.update(row)["two_frame"]
        prior = self.memory.prior_mm
        n,bad = pc.evidence(packet["pieces"],pm.pack(prior,self.memory.labels))
        self.lost = self.lost or (bad>=2 and bad*2>n)
        if self.last_seen is None:
            self.last_seen = [t for _ in full]
            renewed = list(range(len(full)))
        else:
            renewed = refresh(prior,self.memory.labels,packet,self.last_seen)
        predicted = visible if self.lost else full
        age_ms = ([self.now-t]*len(visible) if self.lost else [self.now-s for s in self.last_seen])
        tracks,summary = native
        result = native
        matched = 0
        if self.arm=="xy":
            trial,matched = push_routes.correct(tracks,predicted)
            result = trial,summary
        elif self.arm=="cohort" and self.last_seen:
            result = cohort(car,predicted,age_ms,dt,packet["regions"],self.derived)
        self.events.append(dict(ms=self.now,eligible=n,conflicts=bad,fallback=self.lost,
                              confirmed=renewed,ages_ms=age_ms,paired=matched,
                              native_slots=int(((tracks[:,4]>=0)&(tracks[:,5]>=.14)).sum()),
                              offered_slots=int(((result[0][:,4]>=0)&(result[0][:,5]>=.14)).sum())))
        return result

    @contextmanager
    def install(self,bot):
        check(not self.events and bot.side==0 and isinstance(bot.belief,MultiBelief),
              "new red camera session required")
        belief = bot.belief
        command, update = bot.command, belief.update

        def clock(*args,**kw):
            self.now = round(kw["elapsed_s"]*1000)
            try:
                return command(*args,**kw)
            finally:
                self.now = None

        def combine(car,detections,new_cam,dt_control=.15,coverage=None):
            check(new_cam and self.pending is not None and abs(dt_control-.15)<1e-6, "sensor gap")
            packet,_ = self.pending
            check(len(packet["pieces"])==len(detections) and
                  np.array_equal(np.asarray(belief.regions),np.asarray(packet["regions"])),
                  "detection or coverage changed")
            # Sensor confidence gates in the native interface remain authoritative.
            for h,(x,y,team,value,age) in zip(packet["pieces"],detections,strict=True):
                check(abs(x-h["x"])<.001 and abs(y-h["y"])<.001 and abs(age-.1)<1e-6 and
                      TEAM[h["team"]]==team and pf.VALUES.get(h["kind"],0)==value, "inconsistent fix")
            return self.adapt(car,update(car,detections,new_cam,dt_control,coverage),dt_control)

        with override(bot,"command",clock),override(belief,"update",combine):
            yield
        check(self.pending is None, "unused exposure")
