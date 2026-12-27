"""Measure front-crop evidence at the actual observation slots of archived starts."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import cv2

from hardware_v3.stop.log import check
from . import quality_turn as turn, edge_data as data
from .edge_view import VisibleBox,iou
from .edge_signal import Monitor

q,p,runs = turn.q,turn.p,turn.runs
MS = p.m.MS
STARTS = ((8130000,415),(8130009,445),(8130011,510))
# Add 7 ms per serial auxiliary pass to the original synthetic schedule.
EXTRA_MS = 7


def exposures(z):
    for i,pair in enumerate(z["paired"]):
        base = 150*i
        if i:
            for j in range(2):
                a = z["extra"][2*i-2+j]
                yield a["sensor_ns"]//MS, a["ready_ns"]//MS+EXTRA_MS*(j+1),a["pose"],a["detections"],a["rectified"]
        view = next(v for v in z["frame_trace"][2*i:2*i+2] if v["camera"]=="front")
        yield base+50,base+135+EXTRA_MS,view["pose"],pair["detections"],view["image_sha256"]


def archived():
    root = q.ROOT
    summary = json.loads((root/"inward"/"summary.json").read_bytes())
    master = json.loads((root/"matches"/"finished.json").read_bytes())
    for group,k in q.cases():
        if group not in ("held","empty_new"):
            continue
        f = q.filename(root/"matches","near",k)
        check(runs.digest(f)==master["files"][f.name],"changed parent")
        yield k,0.,f
        if k[:2] in STARTS and k[2]=="return":
            for angle in turn.ANGLES[1:]:
                f = q.filename(root/"inward",f"{angle:g}_parent",k)
                check(runs.digest(f)==summary["files"][f.name],"changed inward case")
                yield k,angle,f


def labelled(z,net):
    fixture = p.Fixture(z["seed"],z["dx"],z["rival"])
    lenses = fixture.rig[0]
    cfg = dict(profiles={k:l["profile"] for k,l in lenses.items()},source="synthetic")
    warp = p.c.closed_loop.calibrate.prepare(cfg,"front",lenses["front"])
    monitor = Monitor(net)
    rows = []
    for ms,ready,pose,dets,expected in exposures(z):
        if z["rival"]=="absent":
            rel = (310.,0.,0.)
        else:
            x,y = p.c.path(z["rival"],z["dx"],ms/1000)
            fx,fy,_ = fixture.rig[2]["front"]
            rel = (x-pose[0]-fx,y-pose[1]-fy,0.)
        im,tag,mask = data.render(z["seed"],rel,z["rival"]!="absent")
        pixels = cv2.remap(im,*warp,cv2.INTER_LINEAR)
        check(sha256(pixels.tobytes()).hexdigest()==expected and (ms%150!=50 or ready<ms+100),
              "rectified evidence or clock mismatch")
        near = next((d["bbox_xyxy"] for d in dets if d["camera"]=="front"),None)
        event = monitor.step(pixels,ms,near)
        visible = data.target(tag,mask)
        hit = event["proposal"]
        event.update(kind=int(visible[7]),area_px=int(visible[8]),center_call=near is not None,ready=ready,
                     matched=bool(hit and visible[0] and iou(hit["box"],visible[3:7])>=.5))
        rows.append(event)
    return rows


def first_signal(rows,field,phase="in"):
    # All intermediate updates up to each paired decision, never future evidence.
    for now in range(150,1951,150):
        values = [r for r in rows if r["ready"]<=now and 0<now-r["ms"]<300]
        if values and values[-1][field] and values[-1][field]["phase"]==phase:
            return now
    return None


def run(dest=data.ROOT):
    cv2.setNumThreads(1)
    out = dest/"play.json"
    if out.exists():
        raise FileExistsError(out)
    net = VisibleBox(dest/"model")
    table = {}
    for k,angle,path in archived():
        runs.resources()
        z = runs.unpack(path)
        with turn.world(angle,"parent") if angle else nullcontext():
            rows = labelled(z,net)
        key = path.stem.split(".json")[0]
        decision = []
        for j,item in enumerate(z["moving_samples"]):
            now = 150*j
            row = z["rows"][j]
            obs = row["observation"]
            if obs:
                d = next(v for v in rows if v["ms"]==now-100)
                check(d["ready"]<=now,"future evidence")
                decision.append(dict(now=now,fix=obs["fix"] is not None,age=item["motion"]["guard"]["age_ms"],
                    pieces=obs["pieces"],rear=any(a["camera"]=="rear" for a in z["paired"][j-1]["detections"]),
                    edge=d["edge"],lk=d["lk"]))
        summary = dict(seed=k[0],dx=k[1],rival=k[2],angle=angle,edge_in=first_signal(rows,"edge"),
                       lk_in=first_signal(rows,"lk"),frames=len(rows),matched=sum(r["matched"] for r in rows),
                       center_calls=sum(r["center_call"] for r in rows),
                       fixes=[d["now"] for d in decision if d["fix"]])
        table[key] = dict(source=runs.digest(path),summary=summary,decision=decision,exposures=rows)
        if k[:2] in STARTS:
            print(k[0],k[2],angle,summary["edge_in"],summary["lk_in"],summary["matched"],summary["center_calls"],
                  [d["now"] for d in decision if d["pieces"] or d["rear"]],flush=True)
    result = dict(model=net.digest,threshold=net.cut,assumed_added_ms=EXTRA_MS,
                  scripts={s:runs.digest(Path(__file__).with_name(s+".py"))
                           for s in ("edge_view","edge_signal","edge_data","edge_flow","edge_play")},table=table)
    p.c.write(out,result,True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=data.ROOT)
    run(**vars(cli.parse_args()))
