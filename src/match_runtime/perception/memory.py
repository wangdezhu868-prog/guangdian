"""Exposure-time plate memory with native SORT recovery and new track births."""
from collections import Counter
from copy import copy
from math import dist

import numpy as np

from rival_vision import push_memory as pm
from rival_vision.push_follow import Center, paired
from vision.detect import VALUES
from vision.tracking import _full_disc_in_polygon
from vision_net.infer import LIMITS

STEP_NS = 5_000_000  # fixed MuJoCo step, not a sensor timestamp
TTL_NS = 2_000_000_000  # vision.tracking.PieceMap default


def _move(engine, target_ms, xy):
    # Interpolate the already elapsed leg between measured odometry samples.
    start = engine.time
    origin = engine.data.qpos[:2]*1000.
    while engine.time<target_ms:
        t = min(target_ms,engine.time+150)
        engine.propagate(t,origin+(xy-origin)*((t-start)/(target_ms-start)))


class Memory:
    """One 294 mm fixed-board world, committed only at camera exposure times.

    The original PushMemory.update fixes both latency and first-frame cohort.
    Reuse its integration, but admit unmatched camera detections at *every*
    exposure. Predict decisions on scratch data so a later-arriving image
    between two decisions does not travel backwards in the committed world.
    """
    def __init__(self):
        self.engine = pm.PushMemory()
        self.scratch = pm.sim.mj.MjData(self.engine.model)
        self.reset()

    def reset(self):
        pm.sim.mj.mj_resetData(self.engine.model,self.engine.data)
        self.items,self.filters = [],[]
        self.last = self.origin = None
        self.births = self.removed = self.sequence = 0

    def _ms(self, t):
        return ((t-self.origin)//STEP_NS)*5

    def update(self, t, own_mm, hits, regions):
        if type(t) is not int or t<0 or self.last is not None and t<=self.last:
            raise ValueError("non-increasing chess exposure")
        own = np.asarray(own_mm,dtype=float)
        if own.shape!=(2,) or not np.isfinite(own).all():
            raise ValueError("invalid exposure odometry")
        if self.last is None or t-self.last>TTL_NS:
            self.removed += len(self.items)
            self.items,self.filters,self.origin = [],[],t
        engine = self.engine
        ms = self._ms(t)
        if self.items:
            _move(engine,ms,own)
        visible = [_full_disc_in_polygon(p,pm.RADIUS) for p in regions]
        covered = lambda xy:any(test(*xy) for test in visible)
        raw = pm.points(hits)
        disks = engine.data.qpos[4:].reshape(32,3)
        velocity = engine.data.qvel[4:].reshape(32,3)
        pos = disks[:len(self.items),:2]*1000.
        valid = [i for i,h in enumerate(self.items) if t-h["seen_ns"]<=TTL_NS]
        # Hungarian matching on plate predictions first. Only unmatched rows
        # get the second chance from the project's independent SORT centers.
        matches = {}
        sort = [f.step() for f in self.filters]
        for prior in (pos,sort):
            old = [i for i in valid if i not in matches.values()]
            fresh = [j for j in range(len(hits)) if j not in matches]
            if not old or not fresh:
                break
            predicted = pm.pack([prior[i] for i in old],[self.items[i] for i in old])
            for i,j in paired(predicted,[hits[j] for j in fresh]).items():
                matches[fresh[j]] = old[i]

        chosen = []
        stock = Counter()
        # A fresh observation always has priority over a held prediction.
        for j in sorted(range(len(hits)),key=lambda j:-hits[j].get("detector_score",0.)):
            if len(chosen)>=32:
                break
            item = dict(hits[j],seen_ns=t,misses=0)
            key = item["team"],item["kind"]
            if key[1] in LIMITS and stock[key]>=LIMITS[key[1]]:
                item.update(kind="unknown",value=None,kind_confidence=0.)
            stock[key] += 1
            i = matches.get(j)
            if i is None:
                self.sequence += 1
                self.births += int(self.last is not None)
                item["id"] = self.sequence
                filt = Center(raw[j])
            else:
                item["id"] = self.items[i]["id"]
                filt = self.filters[i]
                filt.observe(raw[j])
                # As in PushMemory(full), a clipped rim is not a reliable
                # correction of a nearby contact estimate.
                if not covered(raw[j]) and dist(pos[i],raw[j])<=pm.RADIUS:
                    item.update(x=float(pos[i,0]),y=float(pos[i,1]))
            chosen.append((item,filt,i))

        for i in sorted(valid,key=lambda i:-self.items[i]["seen_ns"]):
            if i in matches.values() or len(chosen)>=32:
                continue
            x,y = map(float,pos[i])
            item = self.items[i]
            misses = item["misses"]+int(covered((x,y)))
            key = item["team"],item["kind"]
            if (misses>=2 or not (0<=x<=3000 and 0<=y<=2000) or
                    stock[key]>=LIMITS.get(key[1],32) or
                    any(dist((x,y),(h["x"],h["y"]))<57. for h,_,_ in chosen)):
                continue
            stock[key] += 1
            chosen.append((dict(item,x=x,y=y,misses=misses),self.filters[i],i))
        self.removed += len(self.items)-sum(i is not None for _,_,i in chosen)
        self.items = [item for item,_,_ in chosen]
        self.filters = [f for _,f,_ in chosen]
        # Repack compact MuJoCo slots while preserving the matched disk's
        # velocity and yaw. Empty slots are parked outside the enclosed field.
        old_v,old_yaw = velocity.copy(),disks[:,2].copy()
        velocity.fill(0.)
        disks[:,2] = 0.
        engine.data.qacc_warmstart.fill(0.)
        for j,(_,_,i) in enumerate(chosen):
            if i is not None:
                velocity[j] = old_v[i]
                disks[j,2] = old_yaw[i]
        engine.initialize(ms,own,self.items)
        self.last = t

    def predict(self, now, own_mm, fresh, start_ns):
        if self.last is None or not self.items or now-self.last>TTL_NS:
            return []
        if now<self.last:
            raise ValueError("decision before exposure")
        trial = copy(self.engine)
        trial.data = self.scratch
        for name in ("qpos","qvel","qacc_warmstart"):
            getattr(trial.data,name)[:] = getattr(self.engine.data,name)
        trial.data.time = self.engine.data.time
        _move(trial,self._ms(now),np.asarray(own_mm,dtype=float))
        xy = trial.data.qpos[4:].reshape(32,3)[:len(self.items),:2]*1000.
        result = []
        for h,(x,y) in zip(self.items,xy,strict=True):
            seen = h["seen_ns"]
            if now-seen<=TTL_NS and 0<=x<=3000 and 0<=y<=2000:
                result.append(dict(h,x=float(x),y=float(y),value=VALUES.get(h["kind"]),
                                   age_s=(now-seen)/1e9,last_seen=(seen-start_ns)/1e9,
                                   observed=seen in fresh))
        return result
