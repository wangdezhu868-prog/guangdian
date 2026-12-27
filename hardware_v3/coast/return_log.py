"""Read-only west-facing return diagnostics. No policy, dispatch or devices.

Direct use with a frozen exposure pose buffer and an explicit clock origin:

    batch = stack.infer(frames, pose_at)
    ready_ns = clock_ns()  # same clock as the original sensor stamps
    if batch is not None and set(batch[3]) == {"front", "rear"}:
        samples.append(from_batch(batch, pose_at, source=source,
                                  start_ns=start_ns, ready_ns=ready_ns))
    # After the last pair, call analyze(samples) on one nonempty run.

To retain minimal evidence on an existing record-only LiveShadow instead:

    def collect_return(live, args, subscribe_pose, unsubscribe_pose, *,
                       error_mm, yaw_tolerance_deg):
        if live.source != "pi" or live.team != "red" or live.start is not None:
            raise ValueError("need a new west-home Pi observer")
        pose_handle = subscribe_pose(live.pose)
        try:
            with capture(live) as tap:
                shadow = live.capture(args)  # starts and joins its own workers
        finally:
            unsubscribe_pose(pose_handle)
        archive = tap.finish(shadow)
        return archive, analyze(archive, error_mm=error_mm,
                                yaw_tolerance_deg=yaw_tolerance_deg)

Supply the configured LiveShadow, explicit Pi front/rear acquisition arguments
and an independent pose subscription on the same CLOCK_BOOTTIME clock. Use
the observation start after warmup, not the recorder's earlier session origin.
The default yaw tolerance requires exactly 180 degrees modulo a full turn.
Check report["counts"].get("evaluated", 0) before interpreting a run.

The hook stores anonymous chess centers only, never image buffers, object IDs,
policy inputs or reference snapshots. It adds callback overhead. Analyze and
serialize after joining. A direction is a field-space hypothesis (+Y left,
-Y right at yaw 180), never evidence of a commanded or executed motion.
"""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import gzip
import json
from math import isfinite, remainder
from numbers import Real
from pathlib import Path
from unittest.mock import patch

from . import return_target as rt

MS = 1_000_000
MAX_NS = rt.AGE*MS
CAMERAS = ("front","rear")
SCHEMA = "return_log_1"
check = rt.check


def _ns(t):
    check(type(t) is int and t>=0,"need nonnegative integer nanoseconds")
    return t


def _seconds_ns(t):
    check(type(t) in (int,float) and isfinite(t) and t>=0,"invalid exposure seconds")
    return round(t*1e9)


def _pose(value):
    if value is None:
        return None
    x,y,yaw = value
    # PoseBuffer returns numpy scalar values, including at exact exposures.
    check(all(isinstance(v,Real) and not isinstance(v,bool) and isfinite(v)
              for v in (x,y,yaw)),"invalid measured pose")
    return [*rt.xy((float(x),float(y))),float(yaw)]


def from_batch(batch, pose_at, *, start_ns, ready_ns, source):
    """Convert one CameraStack.infer result. Times in batch are relative seconds.

    pose_at must be the same frozen buffer as used in infer. ready_ns is the
    observed completion time, not a latency assumption. No delivery is implied.
    """
    check(source in ("pi","synthetic") and batch is not None,"source and camera batch required")
    epoch,packet,_,times = batch
    check(type(epoch) is int and epoch>=0,"missing camera generation")
    check(set(times)==set(CAMERAS) and sorted(packet["views"])==list(CAMERAS)
          and packet["frame"]=="field" and packet["units"]=="mm","expected field-mm stereo pair")
    views = packet.get("chess_views",packet["views"])
    check(views and len(set(views))==len(views) and set(views)<=set(times),"bad chess views")
    stamps = {k:_ns(start_ns)+_seconds_ns(t) for k,t in times.items()}
    check(_ns(ready_ns)>=max(stamps.values())==start_ns+_seconds_ns(packet["time_s"]),
          "future exposure or packet mismatch")
    images = {k:dict(pose=_pose(pose_at(times[k])),points=[]) for k in views}
    for hit in packet["pieces"]:
        # mind_camera.combine keeps geometry from the winning view. Its id is
        # local to a batch and its other views must not manufacture extra hits.
        view = hit.get("view")
        check(view in images and "last_seen" in hit and
              start_ns+_seconds_ns(hit["last_seen"])==stamps[view],"unattributed or stale hit")
        images[view]["points"].append(list(rt.xy((hit["x"],hit["y"]))))
    return dict(source=source,start_ns=start_ns,epoch=epoch,exposure_ns=stamps,
                infer_ns=ready_ns,ready_ns=ready_ns,stage="infer",images=images)


def _shadow(record):
    check(record.get("shadow_only") is True and record.get("sent_frames")==0,
          "read-only shadow log required")
    source = record.get("source")
    check(source in ("pi","synthetic") and
          record.get("clock")==("CLOCK_BOOTTIME" if source=="pi" else "synthetic_ns"),
          "unknown source or clock")
    return source,_ns(record["start_ns"])


def _key(stamps):
    check(set(stamps)==set(CAMERAS),"missing camera timestamps")
    return tuple(_ns(stamps[k]) for k in CAMERAS)


def _join(record,samples):
    source,start = _shadow(record)
    receipts = {}
    for row in record["rows"]:
        obs = row["observation"]
        if obs is None:
            continue
        pair = _key(obs["exposure_ns"])
        check(pair not in receipts and max(pair)<=_ns(obs["begin_ns"])<=_ns(obs["ready_ns"])
              <=_ns(row["tick_ns"]),"invalid shadow receipt")
        receipts[pair] = obs,row["tick_ns"]
    batches = []
    for sample in samples:
        check((sample["source"],sample["start_ns"])==(source,start),"wrong observer run")
        receipt = receipts.pop(_key(sample["exposure_ns"]),None)
        if receipt is None:
            check(sample["stage"]=="infer","missing receipt for contact frame")
            batches.append(dict(sample,stage="undelivered"))
            continue
        obs,tick = receipt
        images = sample["images"]
        check(sorted(obs["chess_views"])==sorted(images) and
              obs["pieces"]==sum(len(i["points"]) for i in images.values()),
              "different detection packet")
        if sample["stage"]=="infer":
            check(obs["begin_ns"]<=sample["ready_ns"]<=obs["ready_ns"],"inference clock mismatch")
        batches.append(dict(sample,stage="shadow",ready_ns=obs["ready_ns"],delivered_ns=tick))
    check(not receipts,"missing chess coordinates or exposure pose for a delivered packet")
    return dict(schema=SCHEMA,source=source,start_ns=start,batches=batches)


class _Tap:
    def __init__(self):
        self.samples = []
        self.errors = 0

    def finish(self,record):
        check(not self.errors,"incomplete detection hook log")
        return _join(record,self.samples)


@contextmanager
def capture(live):
    """Opt in on a single LiveShadow producer. No I/O or Selector in callback."""
    check(live.car.setting=="observe" and not live.closed,"need an open record-only observer")
    tap = _Tap()
    original = live.stack.infer
    def hook(frames,pose_at,**kwargs):
        batch = original(frames,pose_at,**kwargs)
        try:
            # LiveShadow._take freezes pose_at before inference. Reading it
            # here cannot pull a newer odometry update from the live queue.
            done = live.clock()
            check(batch[0]==live.stack.generation,"stack generation changed")
            tap.samples.append(from_batch(batch,pose_at,source=live.source,
                                          start_ns=live.start,ready_ns=done))
        except (KeyError,ValueError,TypeError,IndexError):
            tap.errors += 1  # refuse the audit without suppressing the original packet
        return batch
    with patch.object(live.stack,"infer",hook):
        yield tap


def _contact(data):
    """Only the detector, tapped exposure poses and observer receipts are used."""
    record = data["record"]
    source,start = _shadow(record)
    check(source=="synthetic","contact_view_1 is a synthetic fixture")
    poses = {}
    for f in data["frames"]:
        key = _ns(f["elapsed_ns"]),f["camera"]
        check(key not in poses and key[1] in CAMERAS,"duplicate or unsupported contact camera")
        poses[key] = _pose(f["pose"])
    samples = []
    for packet in data["packets"]:
        offset = _ns(packet["ms"])*MS
        images = {k:dict(pose=poses.pop((offset,k)),points=[]) for k in CAMERAS}
        for hit in packet["pieces"]:
            images[hit["view"]]["points"].append(list(rt.xy((hit["x"],hit["y"]))))
        samples.append(dict(source=source,start_ns=start,epoch=None,stage="contact",
                            exposure_ns=dict.fromkeys(CAMERAS,start+offset),images=images))
    check(not poses,"unmatched contact poses")
    return _join(record,samples)


def _abstention(method,frame,previous,error,max_x_mm):
    """Name only verifiable exclusions. Selector has no internal rejection trace."""
    if not frame.points:
        return "no_detections"
    bound = rt.LINE+rt.RADIUS
    if method!="near":
        bound = max(bound,frame.car[0]+rt.CLEAR)
    n = sum(bound+error<x<=max_x_mm and abs(y-rt.Y)>error for x,y in frame.points)
    if not n:
        return "outside_candidate_gate"
    if method=="track" or method=="hybrid" and n>1:
        return ("no_previous_detections" if not previous or not previous.points
                else "association_approach_or_tie")
    return "opposite_side_tie"


def analyze(data, *, error_mm=0., yaw_tolerance_deg=0., max_x_mm=1100.):
    """Replay one run. Untimed, anonymous count-only LiveShadow logs cannot be used.

    Each unique exposure has its own row. Asynchronous sensors keep separate
    histories. Never copy a point onto a later exposure. Selector's integer
    clocks floor relative times; all expiry tests first use raw ns. The
    150 ms limit is inclusive for both age and successive capture spacing,
    as in return_target.Selector and assign. Only delivered samples can
    change delivered history. A direct infer-only experiment is separate.
    """
    check(isfinite(yaw_tolerance_deg) and 0<=yaw_tolerance_deg<90,"invalid heading tolerance")
    check(isfinite(error_mm) and 0<=error_mm<=rt.RADIUS,"invalid coordinate uncertainty")
    if isinstance(data,list):
        check(data,"need at least one attributed batch")
        data = dict(schema=SCHEMA,source=data[0]["source"],start_ns=data[0]["start_ns"],batches=data)
    if data.get("schema")=="contact_view_1":
        data = _contact(data)
    check(data.get("schema")==SCHEMA,"need from_batch or capture log; counts lack exposure poses and centers")
    start,source = _ns(data["start_ns"]),data["source"]
    check(source in ("synthetic","pi"),"unknown source")
    rows,history,last = [],{},{}
    rt.Selector("track",error_mm,max_x_mm=max_x_mm)  # validate even for an empty capture
    prior_ready = start
    prior_delivery = basis = None
    for batch in data["batches"]:
        check((batch["source"],batch["start_ns"])==(source,start),"mixed runs")
        stamps,images = batch["exposure_ns"],batch["images"]
        pair = _key(stamps)
        check(images and set(images)<=set(CAMERAS),"invalid chess views")
        ready = _ns(batch["ready_ns"])
        check(start<=min(pair) and max(pair)<=ready and prior_ready<=ready,"invalid pair clock")
        inferred = batch.get("infer_ns")
        if inferred is not None:
            check(max(pair)<=_ns(inferred)<=ready,"inference clock mismatch")
        prior_ready = ready
        stage = batch["stage"]
        check(stage in ("shadow","infer","undelivered"),"unknown availability")
        mode = "infer" if stage=="infer" else "shadow"
        check(basis is None or basis==mode,"mixed inference and delivery histories")
        basis = mode
        delivered = _ns(batch["delivered_ns"]) if stage=="shadow" else None
        if delivered is not None:
            check(delivered>=ready,"delivery before ready")
            # LiveShadow atomically takes one latest packet at a polling tick.
            # An already-ready successor would have replaced the first one.
            check(prior_delivery is None or prior_delivery<=ready and prior_delivery<delivered,
                  "reversed or overlapping shadow deliveries")
            prior_delivery = delivered
        for t in sorted({stamps[k] for k in images}):
            names = tuple(k for k in CAMERAS if k in images and stamps[k]==t)
            check(all(t>last.get(k,-1) for k in names),"reused or reversed exposure")
            last.update(dict.fromkeys(names,t))
            poses = [_pose(images[k]["pose"]) for k in names]
            points = [rt.xy(p) for k in names for p in images[k]["points"]]
            pose = poses[0] if all(p==poses[0] for p in poses) else None
            reason = None
            if max(pair)-min(pair)>35*MS:
                reason = "pair_skew"
            elif stage=="undelivered":
                reason = "not_delivered"
            elif ready-t>MAX_NS:
                reason = "stale_at_ready"
            elif delivered is not None and delivered-t>MAX_NS:
                reason = "stale_at_delivery"
            elif not pose:
                reason = "missing_or_inconsistent_pose"
            elif abs(remainder(pose[2]-180.,360.))>yaw_tolerance_deg:
                reason = "not_facing_west"
            elif len(points)>32:
                reason = "too_many_detections"
            row = dict(views=list(names),capture_ns=t,infer_ns=inferred,ready_ns=ready,stage=stage,
                       delivered_ns=delivered,age_ms=(ready-t)/MS,
                       delivery_age_ms=None if delivered is None else (delivered-t)/MS,
                       pose=pose,detections=len(points),rejection=reason,methods={})
            rows.append(row)
            if reason:
                # An overwritten slot was never received. The last delivered
                # detection remains subject to the raw 150 ms gap and epoch.
                if stage!="undelivered":
                    history.pop(names,None)
                row["methods"] = {k:dict(side=None,reason=reason) for k in rt.METHODS}
                continue
            frame = rt.Frame.from_centres((t-start)//MS,(ready-start)//MS,pose[:2],points)
            prev = history.get(names)
            if (not prev or prev[0]!=batch["epoch"] or t-prev[1]>MAX_NS
                    or prev[2].ms>=frame.ms):
                selectors = {k:rt.Selector(k,error_mm,max_x_mm=max_x_mm) for k in rt.METHODS}
            else:
                selectors = prev[3]
            for k,selector in selectors.items():
                old = selector.previous
                result = selector.step(frame)
                row["methods"][k] = (dict(side=None,reason=_abstention(k,frame,old,error_mm,max_x_mm))
                    if result is None else dict(side=result["side"],reason=None,
                        xy=result["xy"],previous_xy=result["previous_xy"],
                        candidates=result["candidates"]))
            history[names] = (batch["epoch"],t,frame,selectors)
    return dict(scope="offline_field_direction_only",source=source,start_ns=start,
                error_mm=error_mm,yaw_tolerance_deg=yaw_tolerance_deg,max_x_mm=max_x_mm,
                counts=dict(Counter(r["rejection"] or "evaluated" for r in rows)),rows=rows)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--error-mm",type=float,default=0.)
    parser.add_argument("--max-x-mm",type=float,default=1100.)
    parser.add_argument("--yaw-tolerance-deg",type=float,default=0.)
    args = parser.parse_args()
    with (gzip.open if args.archive.suffix==".gz" else open)(args.archive,"rt",encoding="utf8") as f:
        result = analyze(json.load(f),error_mm=args.error_mm,yaw_tolerance_deg=args.yaw_tolerance_deg,
                         max_x_mm=args.max_x_mm)
    print(json.dumps(result,indent=2,allow_nan=False))
