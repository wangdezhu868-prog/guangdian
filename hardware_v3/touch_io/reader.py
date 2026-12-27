"""Host-side passive M294 signal reader. All public timestamps are CLOCK_BOOTTIME ns."""
from __future__ import annotations
import math
import re
import struct
from collections import deque
from copy import deepcopy
from .pico_main import FORMAT,crc16,level

FACES=("front","left","rear","right")
CHANNELS=tuple(f+"."+s for f in FACES for s in ("minus","plus"))
MAX_AGE_MS=180.
CLOCK_PAD_NS=2_000_000
MAX_RX_NS=28_000_000


def require(ok,reason):
    if not ok: raise ValueError(reason)


def ns(n):
    require(type(n) is int and n>=0,"invalid_ns")
    return n


def decode(line):
    if isinstance(line,bytes): line=line.decode("ascii")
    line=line.rstrip("\r\n")
    require(re.fullmatch(r"TC1,[0-9a-fA-F]{106}",line),"frame_format")
    raw=bytes.fromhex(line[4:])
    payload=raw[:-2]
    require(crc16(payload)==int.from_bytes(raw[-2:],"little"),"crc")
    uid,seq,tick,span,flags,*data=struct.unpack(FORMAT,payload)
    require(flags==level(seq),"timing_flags")
    require(1200<=span<=6000 and max(data)<=4095,"scan_range")
    return dict(device=uid.hex(),seq=seq,tick=tick,span=span,level=flags,
                dark=data[:8],lit=data[8:],signal=[a-b for a,b in zip(data[:8],data[8:])])


class Stream:
    """Match GPIO pulse edges to packet timestamps, including after a serial stall.

    Unlocked until two consecutive observed pulses match their coded widths.
    A missing tick, a bad CRC or a timing violation discards the current lock.
    """
    def __init__(self):
        self.uid=None
        self.edges=deque(maxlen=8)
        self.last_rx=-1
        self.last_edge=-1
        self.count=0
        self.reset("startup")

    def reset(self,why):
        self.reason=why
        self.anchor=None
        self.previous=None
        self.locked=False
        self.pulses=0
        self.edges.clear()

    def edge(self,event_ns,value):
        if ns(event_ns)<=self.last_edge or type(value) is not int or value not in (0,1):
            self.reset("edge_order")
            return False
        self.last_edge=event_ns
        self.edges.append((event_ns,value))
        return True

    def accept(self,line,rx_ns):
        try:
            require(ns(rx_ns)>=self.last_rx,"clock_reversed")
            self.last_rx=rx_ns
            row=decode(line)
            if self.uid is None: self.uid=row["device"]
            require(row["device"]==self.uid,"board_changed")
            seq=row["seq"]
            if self.previous is not None:
                prev=self.previous
                require(seq==((prev["seq"]+1)&0xffffffff),"lost_sequence")
                step=(row["tick"]-prev["tick"])&0xffffffff
                require(7000<=step<=14000,"tick_interval")
            self.previous=row
            # GP15 transitions at the start of this exact scan. Edges belonging
            # to later packets may already be queued when USB data arrives.
            if seq==0 or level(seq-1)!=row["level"]:
                while self.edges and self.edges[0][0]<rx_ns-MAX_RX_NS:
                    self.edges.popleft()
                require(self.edges,"missing_edge")
                event,bit=self.edges.popleft()
                require(bit==row["level"] and event<=rx_ns,"edge_mismatch")
                if self.anchor:
                    dt=((row["tick"]-self.anchor[1])&0xffffffff)*1000
                    require(abs(event-self.anchor[0]-dt)<=CLOCK_PAD_NS,"sync_disagreement")
                    if self.anchor[2]==1 and bit==0:
                        self.pulses+=1
                        if self.pulses>=2: self.locked=True
                self.anchor=event,row["tick"],bit
            if not self.locked:
                self.reason="sync_warmup"
                return None
            elapsed=((row["tick"]-self.anchor[1])&0xffffffff)*1000
            require(elapsed<=650_000_000,"sync_timeout")
            sample=self.anchor[0]+elapsed
            lag=rx_ns-sample
            require(max(0,row["span"]*1000-CLOCK_PAD_NS)<=lag<=MAX_RX_NS,"transport_late")
            row.update(sample_ns=sample,rx_ns=rx_ns)
            self.reason=None
            self.count+=1
            return row
        except (ValueError,TypeError,IndexError,struct.error) as exc:
            self.reset(str(exc))
            return None


def raw_quality(r,index):
    require(3170<=r["dark"][index]<=3870,"dark_or_cable")
    require(48<=r["lit"][index]<=3850,"lit_rail")
    require(r["signal"][index]>=35,"dark_gate_or_led")


def validate_profile(cfg,bench=False):
    require(cfg["schema"]==1 and cfg["source"] in ("synthetic","pi"),"profile")
    require(re.fullmatch(r"[0-9a-f]{16}",cfg["device"]),"device")
    require(cfg["channels"]==list(CHANNELS) and len(cfg["cal"])==8,"channel_order")
    for c in cfg["cal"]:
        require(all(type(c[k]) in (float,int) and math.isfinite(c[k]) for k in
                    ("dark","rest","end","press","release","noise")),"finite_cal")
        require(3170<=c["dark"]<=3870 and 35<=c["end"]<c["rest"]<3900 and
                c["rest"]-c["end"]>=120 and .05<=c["release"]<c["press"]<=.65 and
                0<c["noise"]<=(c["rest"]-c["end"])*.12,"unusable_cal")
    if not bench:
        require(cfg.get("stage")=="timed" and len(cfg["timing"])==8,"need independent reference trials")
        for i,c in enumerate(cfg["timing"]):
            require(c["channel"]==i and c["press_n"]>=5 and c["release_n"]>=5 and
                    0<c["max_ms"]<=MAX_AGE_MS and c["miss"]==c["extra"]==0,
                    "failed timing check")


class Detector:
    """Per-channel Schmitt states and two-frame verification, no extrapolation."""
    def __init__(self,cfg):
        self.cal=cfg["cal"]
        self.reset()

    def reset(self):
        self.stable=[None]*8
        self.candidate=[None]*8
        self.count=[0]*8
        self.since=[None]*8

    def sample(self,row,i):
        c=self.cal[i]
        try:
            raw_quality(row,i)
            require(abs(row["dark"][i]-c["dark"])<=120,"ambient_drift")
            span=c["rest"]-c["end"]
            x=(c["rest"]-row["signal"][i])/span
            require(-.20<=x<=1.16,"out_of_travel")
            next_value=True if x>=c["press"] else False if x<=c["release"] else self.stable[i]
            if next_value is None:
                self.candidate[i]=None
                self.count[i]=0
                return dict(valid=False,pressed=None,quality=0.,reason="ambiguous",travel=x)
            if self.candidate[i]!=next_value:
                self.count[i]=0
                self.candidate[i]=next_value
            self.count[i]+=1
            if self.count[i]<2:
                return dict(valid=False,pressed=None,quality=0.,reason="confirming",travel=x)
            if next_value!=self.stable[i]: self.since[i]=row["sample_ns"]
            self.stable[i]=next_value
            if next_value:
                require(row["sample_ns"]-self.since[i]<=15_000_000_000,"extended_hold")
            margin=(x-c["release"]) if next_value else (c["press"]-x)
            quality=max(0.,min(1.,margin/max(.04,4*c["noise"]/span)))
            return dict(valid=True,pressed=next_value,quality=quality,reason=None,travel=x)
        except ValueError as exc:
            self.candidate[i]=None
            self.count[i]=0
            self.stable[i]=None
            return dict(valid=False,pressed=None,quality=0.,reason=str(exc),travel=None)

    def update(self,row):
        return [self.sample(row,i) for i in range(8)]


class Reader:
    """Single owner. Empty constructor is an unavailable sensor, never an unpressed one."""
    def __init__(self,calibration=None,*,source="pi",max_age_ms=MAX_AGE_MS):
        require(source in ("pi","synthetic") and 0<max_age_ms<=MAX_AGE_MS,"configuration")
        self.max_age_ms=float(max_age_ms)
        self.stream=Stream()
        self.cfg=deepcopy(calibration)
        self.source=source
        self.detector=None
        self.muted=[False]*8
        self.released=[False]*8
        self.last_query=-1
        if self.cfg is not None:
            validate_profile(self.cfg)
            require(self.cfg["source"]==source,"source_mismatch")
            self.detector=Detector(self.cfg)
        self.latest=None
        self.halves=None

    def fault(self,reason):
        self.stream.reset(reason)
        self.latest=None
        self.halves=None
        if self.detector: self.detector.reset()
        self.released=[False]*8

    def edge(self,event_ns,value):
        if not self.stream.edge(event_ns,value): self.fault("bad_sync_edge")

    def ingest(self,line,received_ns):
        if not self.detector: return False
        row=self.stream.accept(line,received_ns)
        if not row or row["device"]!=self.cfg["device"]:
            if row: self.fault("device_mismatch")
            self.latest=None
            self.halves=None
            self.detector.reset()
            self.released=[False]*8
            return False
        self.halves=self.detector.update(row)
        for i,half in enumerate(self.halves):
            # A fault is sticky for this reader. Remove load, inspect and replay
            # the rest/actuation test, then create a new Reader.
            if half["reason"] not in (None,"confirming","ambiguous"): self.muted[i]=True
            if self.muted[i] and half["valid"]:
                half.update(valid=False,pressed=None,quality=0.,reason="fault_latched")
            if half["valid"] and not half["pressed"]:
                self.released[i]=True
            if not self.released[i] and half["valid"]:
                half.update(valid=False,pressed=None,quality=0.,reason="need_unloaded_sample")
        self.latest=row
        return True

    def snapshot(self,now_ns):
        ns(now_ns)
        row=self.latest
        if now_ns<self.last_query or row and now_ns<row["rx_ns"]:
            self.fault("query_in_past")
            row=None
        self.last_query=max(self.last_query,now_ns)
        faces=[]
        for j,name in enumerate(FACES):
            age=sample=None
            ok=False
            pressed=None
            quality=0.
            reason="uncalibrated" if self.detector is None else self.stream.reason
            if row:
                sample=row["sample_ns"]
                age=(now_ns-sample+CLOCK_PAD_NS)/1.e6
                pair=self.halves[2*j:2*j+2]
                reason=next((p["reason"] for p in pair if not p["valid"]),None)
                if age>self.max_age_ms: reason="stale"
                if reason is None:
                    ok=True
                    pressed=any(p["pressed"] for p in pair)
                    quality=min(p["quality"] for p in pair)
            faces.append(dict(name=name,valid=ok,pressed=pressed,age_ms=age,
                              sample_ns=sample,quality=quality,reason=reason))
        return dict(source=self.source,valid=all(p["valid"] for p in faces),
                    pressed=[p["pressed"] for p in faces],faces=faces,
                    seq=None if row is None else row["seq"],received_ns=None if row is None else row["rx_ns"])
