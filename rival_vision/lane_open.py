"""Image-only motion evidence beside a stalled, locked-heading scout.

Use actual observations à la OC-SORT, not predictions from stale xy. Compare the
existing Theil-Sen motion estimate on the visible centre and the inner edge.
This observer never publishes a new pose or a chassis request.
"""
from itertools import combinations
from math import dist, isfinite
from statistics import median

MS = 1_000_000
STEP = 150
STRIDE = 16.
SLOPE = 80.
MAX_DRIFT_MM_S = 5.
TARGET = [750.,1000.]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def edges(hit,side,cut):
    if not hit or not cut<=hit["score"]<=1:
        return None
    x,y,r,b = hit["box"]
    if not (0<=x<r<=320 and 0<=y<b<=192 and r-x>=8 and b-y>=8):
        return None
    inner = x-160 if side==1 else 160-r
    return (inner,side*((x+r)/2-160)) if inner>=STRIDE else None


def measure(group,side,cut=.20):
    """One inter-pair window. Input values are timestamped positive detections."""
    check(side in (-1,1) and .2<=cut<=1,"invalid side or score")
    if len(group)!=4 or any(b[0]-a[0]!=50 for a,b in zip(group,group[1:])):
        return None
    points = [edges(hit,side,cut) for t,hit in group]
    if any(x is None for x in points):
        return None
    report = {}
    for channel,series in zip(("inner","center"),zip(*points),strict=True):
        slope = median(1000.*(series[j]-series[i])/(group[j][0]-group[i][0])
                       for i,j in combinations(range(len(group)),2))
        delta = series[-1]-series[0]
        report[channel] = dict(delta=round(delta,3),slope=round(slope,3),
                               outward=delta>=STRIDE and slope>=SLOPE)
    return report


def aligned(row,now,start):
    """Only a first use of this same delivered pair counts. No across-tick reuse."""
    obs = row["observation"]
    use = (row["policy_use"] or {}).get("camera")
    at = start+now*MS
    if (not obs or not use or row["tick_ns"]!=at or obs["exposure_ns"]!=use["exposure_ns"]
            or set(use["exposure_ns"])!={"front","rear"} or len(set(use["exposure_ns"].values()))!=1
            or use["delivered_ns"]!=at or use["ready_ns"]!=obs["ready_ns"]):
        return None
    t = use["exposure_ns"]["front"]
    if not (max(use["exposure_ns"].values())<=use["ready_ns"]<=at
            and 0<at-min(use["exposure_ns"].values())<=STEP*MS and (t-start)%MS==0):
        return None
    return (t-start)//MS


class Observer:
    """One track per synthetic start. Only use last known side to orient the test."""
    def __init__(self,start_ns,cut=.2):
        self.start = start_ns
        self.cut = cut
        self.last = -1
        self.side = self.stamp = self.received = self.previous = self.target = None

    def observe(self,now,row,packets,guard):
        check(type(now) is int and now>self.last,"non-monotone decision")
        self.last = now
        prev,self.previous = self.previous,None
        obs,ex = row["observation"],row["policy_execution"]
        t = aligned(row,now,self.start)
        if (row["policy_use"] or {}).get("fix") or (obs and obs["fix"]):
            self.side = self.stamp = self.target = None
        if not ex or t is None:
            return None
        car = ex["route_input"]["car_v2"][:2]
        live = (row["policy_use"] or {}).get("fix")
        if live or obs["fix"]:
            self.side = self.stamp = self.target = None
            fix = obs["fix"]
            if live and fix and tuple(fix["cameras"])==("front",) and live["exposure_ns"]==self.start+t*MS:
                dx,dy = [a-b for a,b in zip(fix["xy"],car,strict=True)]
                route = ex["route_input"]["remaining_mm"]
                if (0<dx<=523 and 0<abs(dy)<328 and route and route[0]==TARGET
                        and ex["execute"]["active_skill"]==8):
                    self.side = 1 if dy>0 else -1
                    self.stamp,self.received,self.target = t,now,route[0].copy()
            return None
        if self.stamp is None or not 0<now-self.stamp<1500:
            return None
        current = packets.get(t)
        if (not current or not current["pair"] or current["ms"]!=t or
                current["ready"]*MS+self.start!=obs["ready_ns"] or
                not current["ready"]<=current.get("side_ready",now+1)<=now):
            return None
        self.previous = now,t
        if prev!=(now-STEP,t-STEP) or guard["action"]!="stale" or guard["age_ms"]!=now-self.stamp:
            return None
        samples = []
        for ts in range(t-STEP,t+1,50):
            packet = packets.get(ts)
            if not packet or packet["ms"]!=ts or packet["pair"]!=(ts in (t-STEP,t)):
                return None
            if not ts<=packet["ready"]<=packet.get("side_ready",now+1)<=now:
                return None
            samples.append((ts,packet["event"]["proposal"]))
        stats = measure(samples,self.side,self.cut)
        if stats is None:
            return None
        # A range of image coordinates is not clearance in mm. Exclude vehicle
        # rotation (fixed by this rig) and measure ego drift since exposure.
        xy = current["pose"][:2]
        drift = 1000.*dist(xy,car)/(now-t)
        rates = [drift]+[20*dist(packets[ts]["pose"][:2],packets[ts+50]["pose"][:2])
                         for ts in range(t-STEP,t,50)]
        if not all(map(isfinite,rates)):
            return None
        peak = max(rates)
        return dict(**stats,side=self.side,anchor_ms=self.stamp,received_ms=self.received,t_ms=t,
                    drift=round(drift,4),still=drift<=MAX_DRIFT_MM_S,
                    peak=round(peak,4),stationary=peak<=MAX_DRIFT_MM_S,
                    skill=ex["execute"]["active_skill"],target=self.target.copy())


def from_edge(z):
    """Normalize 0.17 recordings without enabling the use of future arrivals."""
    poses = {v["elapsed_ns"]//MS:v["pose"] for v in z["frame_trace"] if v["camera"]=="front"}
    poses.update({v["sensor_ns"]//MS:v["pose"] for v in z["extra"]})
    packets = {}
    for rec in z["evidence"]:
        t = rec["ms"]
        main = t%150==50
        packets[t] = dict(ms=t,ready=t+{50:85,100:55,0:25}[t%150],side_ready=rec["ready"],pose=poses[t],
                          pair=main,event=dict(proposal=rec["proposal"]))
    return packets


def observations(z,cut=.20):
    phased = "trace" in z
    meta = z["trace"] if phased else z
    packets = {v["ms"]:v for v in z["packets"]} if phased else from_edge(z)
    samples = z["samples"] if phased else z["moving_samples"]
    observer = Observer(meta["start_ns"],cut)
    for i,s in enumerate(samples):
        item = observer.observe(i*STEP, meta["rows"][i],packets,s["motion"]["guard"])
        if item:
            yield dict(now=i*STEP,**item)


def first(z,channel="inner",cut=.2):
    return next((v for v in observations(z,cut) if v["still"] and v[channel]["outward"]),None)
