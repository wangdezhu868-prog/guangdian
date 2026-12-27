"""Passive callback recorder. Never opens a serial port, GPIO or camera."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from functools import reduce
from operator import xor
from threading import Lock
import json
import math
import struct
import time
from hardware_v3.electronics.chassis_link import decode

CLOCK="CLOCK_BOOTTIME"
HORIZONS=(.15,.3,.6,1.2,3.)


def boot_id():
    return sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()


def ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def check(ok,why):
    if not ok: raise ValueError(why)


def stamp(value):
    check(type(value) is int and value>=0,"require nonnegative integer ns")
    return value


def xy(value):
    check(len(value)==2 and all(math.isfinite(v) for v in value),"finite xy pair required")
    return list(map(float,value))


def actual_velocity(frame):
    """D/GMR wire bytes, forward/left in mm/s and CCW yaw in milliradians/s."""
    check(len(frame)==11 and frame[:3]==b"\x7b\x00\x00" and frame[-1]==0x7d
          and frame[-2]==reduce(xor,frame[:-2]),"invalid WHEELTEC D motion frame")
    return struct.unpack(">hhh",frame[3:9])


def brightness(image,roi):
    """An independently measured light patch ROI. Mean used only for offline clock checks."""
    x,y,w,h=roi
    check(all(type(i) is int for i in roi) and min(x,y)>=0 and min(w,h)>0 and
          x+w<=image.shape[1] and y+h<=image.shape[0],"invalid light patch")
    return float(image[y:y+h,x:x+w].mean())


class Recorder:
    """Buffer compact events in RAM. Finalize a new file on clean context exit.

    Callbacks accept copies of frames the existing driver already sent or received.
    No callback performs a hardware action. Per-stream ordering is checked on replay.
    """
    def __init__(self,path,run_id,*,source="pi"):
        check(source in ("pi","synthetic") and type(run_id) is str and run_id.strip(),"run/source")
        self.path=Path(path)
        self.meta=dict(kind="header",schema=1,source=source,run_id=run_id,clock=CLOCK,
                       boot=boot_id() if source=="pi" else "SYNTHETIC-BODY")
        self.lock=Lock()
        self.open=False
        self.rows=[]

    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.fp=self.path.open("x",encoding="utf8")
        self.open=True
        return self

    def __exit__(self,exc_type,exc,tb):
        with self.lock:
            self.open=False
        with self.fp:
            for v in [self.meta,*self.rows,dict(kind="end",events=len(self.rows),clean=exc is None)]:
                self.fp.write(json.dumps(v,allow_nan=False,separators=(",",":"))+"\n")

    def _row(self,kind,**data):
        with self.lock:
            if not self.open: raise RuntimeError("recorder closed")
            self.rows.append(dict(kind=kind,**data))

    def camera(self,seq,sensor_ns,received_ns,ready_ns,opponent_mm=None,velocity_mm_s=None):
        """Ready is actual onboard inference/tracking completion, not copy readiness."""
        check(stamp(sensor_ns)<=stamp(received_ns)<=stamp(ready_ns),"camera order")
        check(velocity_mm_s is None or opponent_mm is not None,"prediction-only observation")
        self._row("camera",seq=stamp(seq),sensor_ns=sensor_ns,received_ns=received_ns,ready_ns=ready_ns,
                  opponent_mm=None if opponent_mm is None else xy(opponent_mm),
                  velocity_mm_s=None if velocity_mm_s is None else xy(velocity_mm_s))

    def tx(self,sent_ns,frame,decision_ns,*,frame_seq=None,brake=False):
        """Record after the existing driver's successful write returns. No MCU ack implied."""
        frame=bytes(frame)
        u,v,r=actual_velocity(frame)
        check(stamp(decision_ns)<=stamp(sent_ns),"command order")
        check(type(brake) is bool and (not brake or (u,v,r)==(0,0,0)),"tag first full zero only")
        self._row("tx",sent_ns=sent_ns,decision_ns=decision_ns,
                  frame_seq=None if frame_seq is None else stamp(frame_seq),brake=brake,wire=frame.hex())

    def policy(self,decision_ns,ready_ns,*,frame_seq=None):
        """Optional once per decision, including ones never sent. No shadow-to-motor link."""
        check(stamp(decision_ns)<=stamp(ready_ns),"policy order")
        self._row("policy", decision_ns=decision_ns,ready_ns=ready_ns,
                  frame_seq=None if frame_seq is None else stamp(frame_seq))

    def feedback(self,received_ns,frame):
        frame=bytes(frame)
        decode(frame)
        self._row("feedback",received_ns=stamp(received_ns),wire=frame.hex())

    def forecast(self,anchor_ns,ready_ns,positions_mm):
        """Anchor is the prediction epoch. Positions are field x-right/y-down mm."""
        check(stamp(anchor_ns)<=stamp(ready_ns) and positions_mm,"forecast order/empty")
        values={str(float(h)):xy(q) for h,q in positions_mm.items()}
        check(len(values)==len(positions_mm) and all(float(h) in HORIZONS for h in values),"horizon")
        self._row("forecast",anchor_ns=anchor_ns,ready_ns=ready_ns,positions_mm=values)

    def segment(self,start_ns,end_ns):
        """One active trial bounded by two marks on the existing onboard log clock."""
        check(stamp(start_ns)<stamp(end_ns),"invalid active window")
        self._row("segment",start_ns=start_ns,end_ns=end_ns)

    def light(self,sensor_ns,exposure_us,level):
        """Bench-only nonperiodic diffuse light changes, before and after test motion."""
        check(0<exposure_us and math.isfinite(exposure_us) and 0<=level<=255,"exposure/brightness")
        self._row("light",sensor_ns=stamp(sensor_ns),exposure_us=float(exposure_us),level=float(level))


def load(path):
    with Path(path).open(encoding="utf8") as f:
        header,*rows,footer=[json.loads(line) for line in f]
    check(header.get("kind")=="header" and header.get("schema")==1 and header.get("clock")==CLOCK and
          header.get("boot") and header.get("run_id") and header.get("source") in ("pi","synthetic"),
          "invalid header")
    check(footer==dict(kind="end",events=len(rows),clean=True),"incomplete callback log")
    fields=dict(camera="sensor_ns",tx="sent_ns",feedback="received_ns",forecast="anchor_ns",light="sensor_ns",
                policy="decision_ns",
                segment="start_ns")
    streams={k:[] for k in fields}
    for v in rows:
        key=v["kind"]
        check(key in fields,"unknown event")
        ts=stamp(v[fields[key]])
        old=streams[key]
        check(not old or ts>old[-1][fields[key]],"duplicate/reversed "+key)
        if key=="camera":
            check(ts<=stamp(v["received_ns"])<=stamp(v["ready_ns"]),"camera times")
            check(stamp(v["seq"])>=0 and (not old or v["seq"]>old[-1]["seq"]),"camera order")
            if v["opponent_mm"] is not None: xy(v["opponent_mm"])
            if v["velocity_mm_s"] is not None:
                check(v["opponent_mm"] is not None,"unmeasured motion")
                xy(v["velocity_mm_s"])
        if key=="tx":
            check(stamp(v["decision_ns"])<=ts and type(v["brake"]) is bool,"command causality")
            if v["frame_seq"] is not None: stamp(v["frame_seq"])
            v["body_mm_s"]=actual_velocity(bytes.fromhex(v["wire"]))
            check(not v["brake"] or v["body_mm_s"]==(0,0,0),"brake must be a full zero")
        if key=="policy":
            check(ts<=stamp(v["ready_ns"]) and (not old or old[-1]["ready_ns"]<=ts),
                  "overlapping or noncausal policy decisions")
            if v["frame_seq"] is not None: stamp(v["frame_seq"])
        if key=="feedback": v["state"]=decode(bytes.fromhex(v["wire"]))
        if key=="forecast":
            p=v["positions_mm"]
            check(stamp(v["ready_ns"])>=ts and p and
                  len(set(map(float,p)))==len(p) and all(float(h) in HORIZONS for h in p),"forecast")
            for q in p.values(): xy(q)
        old.append(v)
    cams={v["seq"]:v for v in streams["camera"]}
    for cmd in streams["policy"]+streams["tx"]:
        i=cmd["frame_seq"]
        if i is not None:
            check(i in cams and cams[i]["ready_ns"]<=cmd["decision_ns"],"future or missing frame used")
    policy={r["decision_ns"]:r for r in streams["policy"]}
    for cmd in streams["tx"]:
        event=policy.get(cmd["decision_ns"])
        if event is not None:
            check(event["ready_ns"]<=cmd["sent_ns"] and event["frame_seq"]==cmd["frame_seq"],
                  "write predates decision completion or exposure mismatch")
    check(len(streams["segment"])==1 and streams["segment"][0]["start_ns"]<
          stamp(streams["segment"][0]["end_ns"]),"require exactly one analysis segment")
    return header,streams
