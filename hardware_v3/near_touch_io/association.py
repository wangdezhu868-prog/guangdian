"""Short timestamped tracks, conservative optical-gate attribution and G10 bench export.

The half-panel has no identity sensor. A unique plausible visual observation is
a hypothesis, not proof that a particular disk, or even a disk, caused the hit.
"""
from __future__ import annotations
import math
from bisect import bisect_right
import numpy as np
from scipy.optimize import linear_sum_assignment
from hardware_v3.touch_io.reader import require,ns,CLOCK_PAD_NS
from vision.detect import VALUES,rotation
from .camera import validate_observations

CONTACT_X=180.5
MAX_INTERVAL_NS=135_000_000
MAX_PRECONTACT_NS=100_000_000
MAX_AGE_NS=180_000_000
PERIOD_NS=150_000_000
BUFFER_NS=100_000_000
SCORE=.60


def point(obj):
    return np.array([obj["x_mm"],obj["y_left_mm"]],float)


def estimate(old,t):
    if old["velocity"] is None:return point(old)
    dt=(t-old["sensor_ns"])*1.e-9
    return point(old)+np.asarray(old["velocity"])*min(dt,.08)


def observe(frames,readout_bound_ms):
    """Linear assignment in the calibrated plane. Retain skipped competitors as vetoes only."""
    require(0<readout_bound_ms<=150,"readout")
    samples=[]
    pending=[]
    previous=last_finish=last_seq=-1
    counter=0
    for f in frames:
        t=ns(f["sensor_ns"])
        seq=ns(f["seq"])
        received=ns(f["received_ns"])
        finish=ns(f["ready_ns"])
        require(t>previous and seq>last_seq and t<=received<=ns(f["copied_ns"])<=finish and
                finish>last_finish and 0<f["exposure_us"]<1e6,"frame order")
        previous,last_seq,last_finish=t,seq,finish
        if not f["active"]:continue
        end=min(received,t+math.ceil(readout_bound_ms*1e6+f["exposure_us"]*1e3))
        require(end>t,"no exposure support")
        objects=f["candidates"]
        validate_observations(objects)
        prior=[o for o in pending if t-o["sensor_ns"]<=MAX_INTERVAL_NS]
        matches={}
        linked=set()
        ambiguous=set()
        if objects and prior:
            pred=np.array([estimate(o,t) for o in prior])
            obs=np.array([point(o) for o in objects])
            cost=np.linalg.norm(pred[:,None,:]-obs[None,:,:],axis=2)
            reach=np.array([min(65.,12.+900.*(t-o["sensor_ns"])*1e-9) for o in prior])
            # Do not encode colour into the spatial assignment. Colour changes
            # are an independent reason to suppress identity propagation.
            cost[cost>reach[:,None]]=1.e6
            row,col=linear_sum_assignment(cost)
            for i,j in zip(row,col):
                value=cost[i,j]
                if value>1.e5:continue
                if (np.count_nonzero(cost[:,j]<=value+10.)>1 or
                    np.count_nonzero(cost[i,:]<=value+10.)>1):
                    ambiguous.add(j)
                    continue
                matches[j]=prior[i]
                linked.add(i)
        pending=[o for i,o in enumerate(prior) if i not in linked]
        latest=[]
        for j,raw in enumerate(objects):
            old=matches.get(j)
            cause=None
            confidence=raw["score"]
            vel=None
            number=None
            if old is None:
                counter+=1
                tid=counter
                cause="ambiguous_track" if j in ambiguous else "one_exposure"
            else:
                tid=old["track"]
                dt=(t-old["sensor_ns"])*1.e-9
                vel=((point(raw)-point(old))/dt).tolist()
                confidence=min(confidence,old["score"])
                if not .012<=dt<=.135 or math.hypot(*vel)>1000.:cause="unstable_speed"
                elif old["color"]!=raw["color"]:cause="changed_color"
                elif old["kind"]==raw["kind"]:number=VALUES.get(raw["kind"])
            if raw["color"] is None or confidence<SCORE: cause="weak_color"
            if any("palette_choice" in v and v["palette_choice"]!=v["color"]
                   for v in (raw,old) if v is not None):cause="palette_disagreement"
            obj=dict(raw,track=tid,sensor_ns=t,end_ns=end,ready_ns=finish,seq=seq,
                     velocity=vel,identity_reason=cause,color_score=confidence,
                     number=None if cause else number)
            latest.append(obj)
        # Suppressed candidates are kept for ambiguity checks. Unmatched old
        # rows cannot independently become G10 measurements.
        samples.append(dict(sensor_ns=t,ready_ns=finish,end_ns=end,seq=seq,current=latest,
                            missing=pending.copy()))
        pending+=latest
    return samples


class Timeline:
    def __init__(self,frames,readout_bound_ms):
        self.rows=observe(frames,readout_bound_ms)
        self.ready=[r["ready_ns"] for r in self.rows]

    def before(self,sample_ns,decision_ns):
        j=bisect_right(self.ready,ns(decision_ns))-1
        while j>=0 and self.rows[j]["end_ns"]>sample_ns:j-=1
        return self.rows[j] if j>=0 else None

    def attribute(self,edge,decision_ns):
        require(edge["channel"] in (0,1) and ns(edge["sample_ns"])<=ns(edge["rx_ns"])<=
                ns(edge["ready_ns"])<=ns(decision_ns),"edge causality")
        t=edge["sample_ns"]
        base=dict(channel=edge["channel"],sample_ns=t,decision_ns=decision_ns,
                  received_ns=edge["rx_ns"],ready_ns=edge["ready_ns"],pressed=edge["pressed"],
                  color=None,points=None,track=None,relative_velocity_mm_s=None,
                  age_ms=(decision_ns-t+CLOCK_PAD_NS)/1e6,visual=None,candidates=[])
        def unknown(reason):
            return dict(base,status="unknown",reason=reason)
        if not edge["pressed"]:return unknown("release")
        if decision_ns-t+CLOCK_PAD_NS>MAX_AGE_NS:return unknown("old_edge")
        # No post-transition exposure may explain an earlier transition.
        frame=self.before(t-CLOCK_PAD_NS,decision_ns)
        if frame is None:return unknown("no_prior_frame")
        base["visual"]={k:frame[k] for k in ("sensor_ns","end_ns","ready_ns","seq")}
        if t-frame["sensor_ns"]>MAX_PRECONTACT_NS:return unknown("stale_view")
        sign=1 if edge["channel"]==1 else -1
        for hidden,objects in ((False,frame["current"]),(True,frame["missing"])):
            for o in objects:
                dt=(t-o["sensor_ns"])*1e-9
                if dt>.16: continue
                px,py=estimate(o,t)
                y=sign*py
                if not -12.<=y<=158.:continue
                # Track extrapolation is capped and never allowed to create a
                # remote contact from the second row. Do not cross the bumper.
                if o["x_mm"]>220. or min(o["x_mm"],px)>CONTACT_X+18.:continue
                cause=o["identity_reason"]
                if hidden:cause="occluded_contender"
                elif not (10.25<=y<=135.85 and 10.25<=sign*o["y_left_mm"]<=135.85):
                    cause="seam_or_corner"
                elif o["velocity"] is not None and o["velocity"][0]>180.:
                    cause="moving_away"
                elif abs(max(CONTACT_X-.55,float(px))-CONTACT_X)>12. or o["x_mm"]<168.5:
                    cause="contact_distance"
                elif dt>.08 and o["x_mm"]>195.:cause="long_projection"
                base["candidates"].append(dict(track=o["track"],x_mm=o["x_mm"],y_left_mm=o["y_left_mm"],
                          raw_color=o["color"],score=o["color_score"],sensor_ns=o["sensor_ns"],
                          ready_ns=o["ready_ns"],estimated_xy_mm=[float(px),float(py)],
                          speed_xy_mm_s=o["velocity"],points=o["number"],veto=cause))
        entries=base["candidates"]
        if not entries:return unknown("no_candidate")
        if len(entries)>1:return unknown("multiple_candidates")
        chosen=entries[0]
        if chosen["veto"]:return unknown(chosen["veto"])
        return dict(base,status="candidate",reason=None,color=chosen["raw_color"],
               points=chosen["points"],relative_velocity_mm_s=chosen["speed_xy_mm_s"],track=chosen["track"])


def g10_rows(timeline,t,pose):
    """Static reference fixture only. Unknown and omitted rows have age=-1 and confidence=0."""
    x0,y0,yaw=pose
    require(np.isfinite(pose).all() and 0<=x0<=3000 and 0<=y0<=2000,"bench placement")
    tr=np.zeros((32,6),float)
    tr[:,4]=-1.
    view=timeline.before(t,t)
    if view is None:return tr.tolist()
    occupied=[]
    for o in sorted(view["current"],key=lambda r:-r["color_score"]):
        age=(t-o["sensor_ns"])*1.e-9
        if not 0<=age<.61 or o["number"] is None or o["identity_reason"] is not None:continue
        if any(q is not o and np.linalg.norm(point(q)-point(o))<57. for q in view["current"]):continue
        xy=rotation(yaw)@np.array([o["x_mm"],-o["y_left_mm"]])+np.array([x0,y0])
        if not (0<=xy[0]<=3000 and 0<=xy[1]<=2000):continue
        occupied.append([float(xy[0]),float(xy[1]),int(o["color"]=="white"),
                          o["number"],age,o["color_score"]])
    require(len(occupied)<=32,"too many pieces")
    tr[:len(occupied)]=np.asarray(occupied).reshape(-1,6)
    return tr.tolist()
