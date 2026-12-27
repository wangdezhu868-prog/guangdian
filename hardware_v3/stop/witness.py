"""Replay an optional stop.capture Y8 recording. Never opens hardware or sends commands."""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from hardware_v3.coast_io.capture import file_digest
from hardware_v3.field.session import read, write
from .capture import corners
from .log import brightness, check, stamp, CLOCK
from .overhead import detector, lens_hash

KIND = "stop_luma"
IDENTITY = ("run_id", "meta_sha256", "pieces")
RANGE = ("first_frame", "last_frame", "count")
LABELS = IDENTITY + RANGE


def finalize(folder, record, roi, fps):
    """Write the completion marker only after successful stream close."""
    raw = folder / "raw.y8"
    w,h = record["profile"]["size"]
    check(record["events"] and raw.stat().st_size == len(record["events"])*w*h,
          "incomplete capture")
    write(folder/"metadata.json", dict(record, kind=KIND, light_roi=roi, requested_fps=fps,
                                      raw_sha256=file_digest(raw), complete=True))


def decode(folder, lens, *, preview=None, interval=None):
    """Reconstruct all corner detections and light readings from the original bytes."""
    meta = read(folder/"metadata.json")
    check(meta["kind"] == KIND and meta["schema"] == 1 and meta["complete"] is True
          and meta["clock"] == CLOCK and meta["run_id"] and meta["boot"]
          and meta["source"] in ("pi", "synthetic"), "wrong or unfinished archive")
    check(meta["profile"] == lens["profile"] and meta["source"] == lens["source"]
          and meta["lens"] == lens_hash(lens) and not lens["reject"]
          and meta["camera"] == lens["camera"], "lens mismatch")
    w,h = meta["profile"]["size"]
    path = folder/"raw.y8"
    n = len(meta["events"])
    check(n and w > 0 and h > 0 and path.stat().st_size == n*w*h, "raw stream length")
    if preview:
        check(interval and 0 <= interval[0] <= interval[1] < n, "select valid frame range")
        check(file_digest(path) == meta["raw_sha256"],"raw stream digest")
        preview.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    det = detector()
    sha = hashlib.sha256()
    prev = prev_seq = -1
    with path.open("rb") as f:
        for i,r in enumerate(meta["events"]):
            check(set(r) == {"sensor_ns","exposure_us","received_ns","seq","saved_ns"},
                  "original exposure metadata required")
            start = stamp(r["sensor_ns"])
            check(prev < start <= stamp(r["received_ns"]) <= stamp(r["saved_ns"])
                  and 0 < r["exposure_us"] < 1e6, "bad exposure or order")
            prev = start
            if r["seq"] is not None:
                check(stamp(r["seq"]) > prev_seq, "duplicate/reversed camera sequence")
                prev_seq = r["seq"]
            block = f.read(w*h)
            check(len(block) == w*h,"truncated frame")
            sha.update(block)
            gray = np.frombuffer(block,np.uint8).reshape(h,w)
            roi = meta["light_roi"]
            # processed_ns refers to capture-side processing only. No online availability
            # is claimed for the subsequently reconstructed corners.
            r.update(corners=corners(gray,det,lens), processed_ns=r["saved_ns"],
                     level=None if roi is None else brightness(gray,roi))
            if preview and interval[0] <= i <= interval[1]:
                ok, png = cv2.imencode(".png",gray)
                check(ok,"PNG encoding")
                with (preview/f"{i:06d}.png").open("xb") as out:
                    out.write(png.tobytes())
        check(not f.read(1) and sha.hexdigest() == meta["raw_sha256"], "raw stream digest")
    meta.update(offline_only=True, meta_sha256=file_digest(folder/"metadata.json"))
    return meta


def label_template(path, trace):
    """Pre-fill the trial identity. Duplicate the row only within this recording."""
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        rows = csv.DictWriter(f,LABELS)
        rows.writeheader()
        rows.writerow({k:trace[k] for k in IDENTITY})


def apply_ranges(trace, rows):
    """Expand ranges both on import and on replay so copied labels cannot cross trials."""
    frames = trace["events"]
    check(rows,"no label identity row")
    for r in rows:
        check(set(r) == set(LABELS) and all(r[k] == str(trace[k]) for k in IDENTITY),
              "label identity mismatch: run_id, meta_sha256 or pieces")
        if all(r[k] == "" for k in RANGE):
            continue
        first,last,count = (int(r[k]) for k in RANGE)
        check(0 <= first <= last < len(frames) and 0 <= count <= trace["pieces"],
              "invalid frame range or contact count")
        for i in range(first,last+1):
            check(frames[i]["count"] is None,"overlapping annotations")
            frames[i]["count"] = count


def annotation(top, settings, pieces, labels=None):
    """Prepare a trace bound to every exposure. Unreviewed contacts remain unknown."""
    check(top.get("kind") == KIND and top.get("offline_only") is True
          and settings["run_id"] == top["run_id"] and settings["source"] == top["source"]
          and settings["mode"] == "fixed_push" and pieces in (1,5,15), "trial / load mismatch")
    sync = settings["sync"]
    check(sync["mode"] in ("shared_host","optical"),"unsupported sync")
    if sync["mode"] == "optical":
        check(top["light_roi"] is not None,"optical sync needs a recorded light ROI")
    frames = [dict(frame=i, sensor_ns=r["sensor_ns"], exposure_us=r["exposure_us"],
                   level=r["level"], count=None) for i,r in enumerate(top["events"])]
    trace = dict(schema=1,source=top["source"],clock=top["clock"],boot=top["boot"],
                run_id=top["run_id"],sync=sync,readout_ns=0,pieces=pieces,
                video_sha256=top["raw_sha256"],meta_sha256=top["meta_sha256"],events=frames)
    if labels is not None:
        with labels.open(encoding="utf-8-sig",newline="") as f:
            rows = csv.DictReader(f)
            check(tuple(rows.fieldnames or ()) == LABELS,"regenerate bound CSV using --label-template")
            trace["label_rows"] = list(rows)
        apply_ranges(trace,trace["label_rows"])
    return trace


def verify(path, top, lens, settings, pieces, trace):
    """Fail closed on a stale top.json, foreign camera, shifted time, or different raw bytes."""
    check(path.name == "raw.y8", "use the original raw.y8 file")
    replay = decode(path.parent, lens)
    check(top == replay, "top log differs from original Y8 replay")
    if trace is not None:
        blank = annotation(replay,settings,pieces)
        check(all(trace[k] == v for k,v in blank.items() if k != "events"),
              "annotation/source mismatch")
        check(len(trace["events"]) == len(blank["events"]) and
              all(dict(a,count=None) == b and "count" in a
                  for a,b in zip(trace["events"],blank["events"])), "changed exposure or frame order")
        if "label_rows" in trace:
            apply_ranges(blank,trace["label_rows"])
            check(trace["events"] == blank["events"],"frame counts differ from bound labels")
    return replay["raw_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--lens",type=Path,required=True)
    parser.add_argument("--top",type=Path,help="new reconstructed corner log")
    parser.add_argument("--trace",type=Path,help="new load annotation JSON")
    parser.add_argument("--settings",type=Path)
    parser.add_argument("--pieces",type=int,choices=(1,5,15))
    parser.add_argument("--labels",type=Path,help="CSV with inclusive frame ranges")
    parser.add_argument("--label-template",type=Path,help="new CSV bound to this recording and piece count")
    parser.add_argument("--preview",type=Path,help="new folder of lossless numbered PNGs")
    parser.add_argument("--frames",type=int,nargs=2,metavar=("FIRST","LAST"))
    args = parser.parse_args()
    if not (args.top or args.trace or args.preview or args.label_template):
        parser.error("provide --top, --trace, --label-template or --preview")
    if bool(args.preview) != bool(args.frames):
        parser.error("--preview and --frames are a pair")
    if (args.trace or args.label_template) and not (args.settings and args.pieces):
        parser.error("--trace and --label-template need --settings and --pieces")
    if args.labels and not args.trace:
        parser.error("--labels needs --trace")
    outputs = [p for p in (args.top,args.trace,args.preview,args.label_template) if p]
    check(len(set(p.resolve() for p in outputs)) == len(outputs),"distinct outputs required")
    check(not any(p.exists() for p in outputs), "output exists")
    top = decode(args.folder,read(args.lens),preview=args.preview,interval=args.frames)
    if args.trace or args.label_template:
        trace = annotation(top,read(args.settings),args.pieces,args.labels)
        if args.label_template:
            label_template(args.label_template, trace)
        if args.trace:
            write(args.trace,trace)
    if args.top:
        write(args.top,top)
    print(top["source"],top["run_id"],len(top["events"]),"frames",top["raw_sha256"])


if __name__ == "__main__":
    main()
