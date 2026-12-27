"""Single-producer V3 stereo inference. Inputs are BGR and original exposure poses.

At the 150 ms policy cadence, capture at decision + 50 ms, then call observe
on the next decision. infer never waits for a decision or hands out a future
result. The latest completed pair wins. All external timestamps are integer
nanoseconds on one clock, all coordinates in field millimetres.
"""
from collections import deque
from pathlib import Path
from time import perf_counter_ns

from .replay import Replay

VIEWS = ("front","rear")
MS = 1_000_000
ROOT = Path(__file__).resolve().parents[3]


def _check(ok,why):
    if not ok:
        raise ValueError(why)


def _clock():
    import time
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def planner_frame(obs):
    """V3 sees the memory pool once in field space. Reflection belongs to the planner."""
    import numpy as np
    from vision.detect import VALUES
    from .memory import TTL_NS
    _check(obs["frame"]=="field" and obs["units"]=="mm" and len(obs["pieces"])<=32,
           "expected a single field observation")
    result = np.full((32,4),-1.,dtype=np.float32)
    result[:,3] = 0.
    for i,h in enumerate(obs["pieces"]):
        age = obs["decision_ns"]-h["seen_ns"]
        _check(type(age) is int and 0<=age and abs(h["age_s"]*1e9-age)<.5,
               "future or relabelled piece exposure")
        if age>TTL_NS:
            continue
        x,y = h["x"],h["y"]
        _check(0<=x<=3000 and 0<=y<=2000,"piece outside field")
        team = {"red":0,"white":1}.get(h["team"],-1)
        value = VALUES.get(h["kind"],0)
        if not .5<=h.get("team_confidence",1.)<=1.:
            team = -1
        if not .5<=h.get("kind_confidence",1.)<=1.:
            value = 0
        result[i] = x,y,team,value
    return result


class Perception:
    """One round and one ordered caller. Use reset at a golden-ball re-rack."""

    def __init__(self,lenses,planes,centers,*,alternate=True,start_ns=0,clock_ns=None):
        import cv2
        from hardware_v3.field import calibrate
        from rival_vision.edge_view import VisibleBox
        from rival_vision.infer import GroundDetector
        from rival_vision.velocity_init import make
        from vision_net.infer import YoloDetector
        from .memory import Memory
        _check(all(set(d)==set(VIEWS) for d in (lenses,planes,centers)),"front and rear required")
        self.source = lenses["front"]["source"]
        _check(self.source in ("pi","synthetic") and type(alternate) is bool,"source or schedule")
        profile = {k:lenses[k]["profile"] for k in VIEWS}
        _check(profile["front"]["id"]!=profile["rear"]["id"],"repeated physical camera")
        obj = dict(source=self.source,profiles=profile)
        self.maps = {}
        for k in VIEWS:
            p = planes[k]
            _check(p["camera"]==k and p["source"]==self.source and p["profile"]==profile[k]
                   and p["plane_z_mm"]==17 and p["image_size_px"]==profile[k]["size"]
                   and p["lens_spec"]==calibrate.lens_spec(lenses[k]),"mismatched rectification")
            self.maps[k] = calibrate.prepare(obj,k,lenses[k])
        cv2.setNumThreads(1)
        folder = ROOT/"rival_vision/results"
        self.chess = YoloDetector(ROOT/"vision_net/xiangqi11n.onnx",threads=1)
        self.foot = GroundDetector(folder/"quality/model",threads=1)
        self.edge = VisibleBox(folder/"edge/model")
        self.tracker = make("native",planes,centers,self.foot.threshold)
        self.memory = Memory()
        self.clock = _clock if clock_ns is None else clock_ns
        self.alternate = alternate
        self.reset(start_ns)

    def reset(self,start_ns=0):
        _check(type(start_ns) is int and start_ns>=0,"invalid round start")
        self.start = start_ns
        self.tracker.reset()
        self.memory.reset()
        self.seq = self.dropped = 0
        self.foot_view = "front"
        self.pending = deque()
        self.last_pair = self.last_ready = self.tick = start_ns-1
        self.fix = self.silhouette = self.active = None

    def infer(self,images,exposure_ns,pose,*,ready_ns=None):
        """Process the rival search view, front silhouette and rotating chess view.

        For skewed frames give separate front/rear timestamp and (x,y,yaw_cw_deg)
        dictionaries from the exposure pose buffer. Only synthetic replay can
        supply a simulated ready time. By default synthetic inference uses one
        serial worker, so an overrun delays the next pair's start as well.
        """
        import cv2
        import numpy as np
        begin = perf_counter_ns()
        stamps = dict(exposure_ns) if isinstance(exposure_ns,dict) else dict.fromkeys(VIEWS,exposure_ns)
        _check(set(images)==set(stamps)==set(VIEWS) and all(type(t) is int for t in stamps.values()),
               "need front/rear BGR and sensor ns")
        lo,hi = min(stamps.values()),max(stamps.values())
        _check(lo>self.last_pair and hi-lo<=35*MS,"duplicate, skewed or reversed exposures")
        _check(lo==hi or isinstance(pose,dict),"skewed pair needs both exposure poses")
        if self.source=="pi":
            _check(ready_ns is None and hi<=self.clock(),"future or simulated Pi clock")
        poses,frames = {},{}
        for k in VIEWS:
            p = np.asarray(pose[k] if isinstance(pose,dict) else pose,dtype=float)
            _check(p.shape==(3,) and np.isfinite(p).all() and 0<=p[0]<=3000 and 0<=p[1]<=2000,
                   "invalid exposure pose")
            stamp = stamps[k]
            _check(stamp not in poses or poses[stamp]==tuple(p),"inconsistent simultaneous pose")
            poses[stamp] = tuple(p)
            image = images[k]
            w,h = self.tracker.cameras[k].size
            _check(image.dtype==np.uint8 and image.shape==(h,w,3),"wrong calibrated BGR frame")
            frames[k] = cv2.remap(image,*self.maps[k],cv2.INTER_LINEAR)
        rect = perf_counter_ns()
        order = (("rear","front")[self.seq%2],) if self.alternate else VIEWS
        packets = {}
        for k in order:
            t = stamps[k]
            p = self.chess.detect(frames[k],self.tracker.cameras[k].cal,poses[t])
            group = packets.setdefault(t,dict(hits=[],regions=[]))
            group["hits"].extend(dict(h,view=k,seen_ns=t,last_seen=(t-self.start)/1e9)
                                 for h in p["pieces"])
            group["regions"].append(p["visible_polygon_mm"])
        chess_done = perf_counter_ns()
        # Single opponent, disjoint front/rear frusta. Stay with the last
        # successful view or cycle after a miss. Only the tracker may confirm
        # a ground fix. The independent forward edge veto runs on every pair.
        foot_views = (self.foot_view,) if self.alternate else VIEWS
        rival = [hit for k in foot_views for hit in
                 self.foot.detect(frames[k],k,(stamps[k]-self.start)/1e9)]
        foot_done = perf_counter_ns()
        edge = self.edge.detect(frames["front"])
        end = perf_counter_ns()
        queue_ms = None
        if ready_ns is None:
            if self.source=="pi":
                ready_ns = self.clock()
            else:
                started = max(hi,self.last_ready,self.tick)
                queue_ms = (started-hi)/MS
                ready_ns = started+(end-begin)
        _check(type(ready_ns) is int and ready_ns>=max(hi,self.last_ready),"invalid result clock")
        timing = dict(exposure_ns=stamps,earliest_ns=lo,ready_ns=ready_ns,queue_ms=queue_ms,
                      chess_views=list(order),
                      foot_views=list(foot_views),
                      rect_ms=(rect-begin)/MS,chess_ms=(chess_done-rect)/MS,
                      foot_ms=(foot_done-chess_done)/MS,edge_ms=(end-foot_done)/MS,
                      infer_ms=(end-begin)/MS)
        self.pending.append((timing,packets,rival,poses,edge))
        # A single miss must not force a second blank at the opposite lens.
        # Revisit the same view while the last confirmed exposure is fresh.
        # This affects scheduling only and never refreshes an old position.
        tracked = self.fix is not None and hi-self.start-round(self.fix.time_s*1e9)<300*MS
        if self.alternate and not rival and not tracked:
            self.foot_view = "rear" if self.foot_view=="front" else "front"
        self.seq += 1
        self.last_pair,self.last_ready = hi,ready_ns
        return dict(timing,exposure_ns=dict(stamps),chess_views=list(order))

    def observe(self,now_ns,own_mm):
        """Consume each packet once. pieces is the candidate pool, detections the raw input."""
        import numpy as np
        begin = perf_counter_ns()
        _check(type(now_ns) is int and now_ns>self.tick,"non-monotone decision")
        own = np.asarray(own_mm,dtype=float)
        _check(own.shape==(2,) and np.isfinite(own).all() and 0<=own[0]<=3000 and 0<=own[1]<=2000,
               "invalid decision odometry")
        self.tick = now_ns
        item = None
        while self.pending and self.pending[0][0]["ready_ns"]<=now_ns:
            self.dropped += int(item is not None)
            item = self.pending.popleft()
        detections,regions,fresh = [],[],set()
        timing = {}
        fix = None
        if item is not None:
            timing,packets,rival,poses,edge = item
            stamps = timing["exposure_ns"]
            age = now_ns-timing["earliest_ns"]
            timing.update(delivered_ns=now_ns,age_ms=age/MS,expired=age>=300*MS)
            if timing["expired"]:
                self.dropped += 1
            else:
                self.active = timing
                at = lambda t:poses.get(self.start+round(t*1e9))
                fix = self.tracker.update(rival,at,(now_ns-self.start)/1e9)
                if fix is not None:
                    self.fix = fix
                self.silhouette = None if edge is None else dict(edge,seen_ns=stamps["front"])
                for t,p in sorted(packets.items()):
                    self.memory.update(t,poses[t][:2],p["hits"],p["regions"])
                    fresh.add(t)
                    detections.extend(dict(h,age_s=(now_ns-t)/1e9,observed=True) for h in p["hits"])
                    regions.extend(p["regions"])
        pieces = self.memory.predict(now_ns,own,fresh,self.start)
        seen = None if self.fix is None else self.start+round(self.fix.time_s*1e9)
        valid = seen is not None and now_ns-seen<300*MS
        silhouette = self.silhouette
        if silhouette is not None:
            age = now_ns-silhouette["seen_ns"]
            silhouette = dict(silhouette,age_s=age/1e9) if age<300*MS else None
        latest = self.active["exposure_ns"] if self.active else {}
        memory = dict(added_after_initial=self.memory.births,removed=self.memory.removed,
                      predicted=sum(not h["observed"] for h in pieces),dropped=self.dropped)
        return dict(units="mm",frame="field",source=self.source,start_ns=self.start,decision_ns=now_ns,
                    earliest_ns=self.active["earliest_ns"] if self.active else None,
                    time_s=(max(latest.values())-self.start)/1e9 if latest else None,
                    new_cam=bool(fresh),pieces=pieces,detections=detections,
                    visible_regions_mm=regions,visible_polygon_mm=[],
                    opponent_xy=self.fix.xy if valid else None,
                    opponent_vxy=self.fix.velocity if valid else None,
                    opponent_age_s=(now_ns-seen)/1e9 if seen is not None else None,
                    opponent_seen_ns=seen,opponent_observed=fix is not None,
                    opponent_first=fix is not None and self.tracker.hits==2,edge=silhouette,
                    timing=dict(timing,observe_ms=(perf_counter_ns()-begin)/MS),memory=memory)
