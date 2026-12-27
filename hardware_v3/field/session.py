"""Session format shared by real Pi acquisitions and synthetic dry runs.

No frame receives a new timestamp during replay. All times are ns on one host.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
import cv2

NAMES=("front","rear","left","right","near")
CLOCK="CLOCK_BOOTTIME"
SKEW_NS=35_000_000
STALE_NS=300_000_000


def write(path,data):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_image(path,image):
    ok,png=cv2.imencode(".png",image,[cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok: raise OSError("encode failed")
    with Path(path).open("xb") as f:
        f.write(png.tobytes())


def load_image(path,size):
    im=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if im is None or (im.shape[1],im.shape[0])!=tuple(size):
        raise ValueError(f"missing, corrupt or wrong size: {path}")
    return im


def _integer(n):
    return type(n) is int and n>=0


def quant(samples):
    if len(samples)==0: return None
    return dict(zip(("p50","p95","p99","max"),
                    np.round(np.percentile(samples,[50,95,99,100]),4).tolist()))


def load(folder):
    root=Path(folder)
    obj=read(root/"session.json")
    if (obj["schema"]!=1 or obj["clock"]!=CLOCK or not _integer(obj["origin_ns"])
            or obj["source"] not in ("pi","synthetic")):
        raise ValueError("unknown clock or session")
    cams=obj["profiles"]
    if not (1<=len(cams)<=2 and set(cams)<=set(NAMES)):
        raise ValueError("invalid camera set")
    if obj.get("sync_mode","off") not in ("off","libcamera"):
        raise ValueError("unknown synchronisation mode")
    if obj.get("sync_mode")=="libcamera" and set(cams)!={"front","near"}:
        raise ValueError("SyncMode requires front and near")
    ids=[p["id"] for p in cams.values()]
    if len(set(ids))!=len(ids) or not all(ids): raise ValueError("duplicate sensor")
    if not _integer(obj["period_ns"]) or not 1e6<=obj["period_ns"]<=1e9:
        raise ValueError("bad nominal period")
    for p in cams.values():
        if len(p["size"])!=2 or any(not _integer(x) or x<32 for x in p["size"]):
            raise ValueError("bad resolution")
        if not p["optics"]: raise ValueError("profile must include optics setup")
    paths=set()
    for r in obj["events"]:
        if obj.get("sync_mode")=="libcamera" and r.get("sync_ready") is not True:
            raise ValueError("libcamera did not report SyncReady")
        if r["camera"] not in cams or not all(_integer(r[k]) for k in ("sensor_ns","received_ns","copied_ns")):
            raise ValueError("invalid event")
        if r.get("sequence") is not None and not _integer(r["sequence"]):
            raise ValueError("invalid sequence")
        if r["storage"] not in ("saved","sample_skip","writer_full"):
            raise ValueError("unknown storage status")
        if r["storage"]=="saved":
            name=r["image"]
            if (not isinstance(name,str) or Path(name).is_absolute() or
                    not (root/name).resolve().is_relative_to(root.resolve())
                    or name in paths or not (root/name).is_file()):
                raise ValueError("missing, repeated or untrusted image path")
            paths.add(name)
    return obj


def clean(obj,cam):
    """Retain only monotonic events in original camera delivery order."""
    valid=[]
    issues=Counter()
    previous=-1
    previous_seq=-1
    previous_copy=-1
    for e in obj["events"]:
        if e["camera"]!=cam: continue
        t=e["sensor_ns"]
        seq=e.get("sequence")
        if not obj["origin_ns"]<=t<=e["received_ns"]<=e["copied_ns"]:
            issues["clock_mismatch"]+=1
        elif t<=previous:
            issues["duplicate" if t==previous else "out_of_order"]+=1
        elif e["received_ns"]<previous_copy:
            issues["receive_order"]+=1
        elif seq is not None and seq<=previous_seq:
            issues["sequence_order"]+=1
        else:
            valid.append(e)
            previous=t
            previous_copy=e["copied_ns"]
            if seq is not None: previous_seq=seq
    return valid,dict(issues)


def pairs(a,b,limit=SKEW_NS):
    """Offline FIFO 1:1 merge. Oldest first, no future resampling or reuse."""
    i=j=0
    while i<len(a) and j<len(b):
        dt=a[i]["sensor_ns"]-b[j]["sensor_ns"]
        if dt < -limit: i+=1
        elif dt > limit: j+=1
        else:
            yield a[i],b[j]
            i+=1
            j+=1


def skew_limit(obj):
    """For the overlapping D54 pair never accept half a frame or more."""
    if set(obj["profiles"])=={"front","near"}:
        return min(SKEW_NS,(obj["period_ns"]-1)//2)
    return SKEW_NS


def audit(obj):
    cams={}
    by={}
    for k in obj["profiles"]:
        e,errors=clean(obj,k)
        by[k]=e
        ts=[x["sensor_ns"] for x in e]
        interval=np.diff(np.array(ts,dtype=np.int64))
        seq=[x.get("sequence") for x in e]
        holes=None if len(seq)<2 or None in seq else sum(j-i-1 for i,j in zip(seq,seq[1:]))
        inferred=int(np.maximum(np.floor(interval/obj["period_ns"]+.5)-1,0).sum())
        age=[(x["copied_ns"]-x["sensor_ns"])/1e6 for x in e]
        lat=[(x["received_ns"]-x["sensor_ns"])/1e6 for x in e]
        cams[k]=dict(valid=len(e),invalid=errors,storage=dict(Counter(x["storage"] for x in e)),
                     rate_hz=round((len(e)-1)*1e9/(ts[-1]-ts[0]),4) if len(e)>1 else None,
                     request_sequence_gaps=holes,estimated_missing_periods=inferred,
                     interval_ms=quant(interval/1e6),receive_ms=quant(lat),copy_ready_ms=quant(age),
                     expired=sum(v>=STALE_NS/1e6 for v in age))
    report=dict(source=obj["source"],clock=obj["clock"],cameras=cams,sync_mode=obj.get("sync_mode","off"))
    if len(by)==2:
        a,b=by
        limit=skew_limit(obj)
        groups=list(pairs(by[a],by[b],limit))
        signed=[(y["sensor_ns"]-x["sensor_ns"])/1e6 for x,y in groups]
        age=[(max(x["copied_ns"],y["copied_ns"])-min(x["sensor_ns"],y["sensor_ns"]))/1e6 for x,y in groups]
        report["pairs"]=dict(order=[a,b],count=len(groups),skew_limit_ms=limit/1e6,
            unmatched={cam:len(es)-len(groups) for cam,es in by.items()},
            median_second_minus_first_ms=float(np.median(signed)) if signed else None,
            abs_skew_ms=quant(np.abs(signed)),older_copy_ready_ms=quant(age),
            stale_pair_count=sum(x>=STALE_NS/1e6 for x in age),
            both_saved=sum(x["storage"]==y["storage"]=="saved" for x,y in groups))
    return report


def saved(obj,cam):
    rows,issues=clean(obj,cam)
    if issues: raise ValueError(f"fix clocks or duplicates before calibration or replay: {issues}")
    return [e for e in rows if e["storage"]=="saved"]


if __name__=="__main__":
    ap=argparse.ArgumentParser(description="Audit sensor time, delivery, pairing and frame loss.")
    ap.add_argument("folder",type=Path)
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    report=audit(load(a.folder))
    if a.out: write(a.out,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
