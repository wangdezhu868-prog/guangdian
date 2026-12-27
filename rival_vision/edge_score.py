"""Reconstruct motion, evidence timing and optional visible-box inference."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np

from hardware_v3.stop.log import check
from . import edge_loop as e
from .edge_signal import Trend
from .edge_view import VisibleBox

q,p,runs,play = e.q,e.p,e.runs,e.play


def evidence(z,net=None):
    events = z["evidence"]
    stream = list(play.exposures(z))
    check(len(stream)==len(events),"extra or missing view")
    trend = Trend()
    again = play.labelled(z,net) if net is not None else None
    for j,(v,(ms,ready,_,_,_)) in enumerate(zip(events,stream,strict=True)):
        check((v["ms"],v["ready"])==(ms,ready),"retimed front exposure")
        box = v["proposal"]
        x = None
        if box is not None:
            a,b,c,d = box["box"]
            check(0<=a<c<=320 and 0<=b<d<=192 and 0<box["score"]<=1,"invalid box")
            x = (a+c)*.5
        check(trend.step(ms,x)==v["edge"],"changed direction")
        if ms%150==50:
            obs = z["rows"][ms//150+1]["observation"]
            check(ready<=ms+100 and len(v["pieces"])==obs["pieces"] and v["views"]==["front","rear"],
                  "inconsistent merged packet")
        else:
            check("pieces" not in v and "views" not in v,"intermediate chess packet")
        if again is not None:
            check(all(again[j][k]==v[k] for k in ("ms","ready","proposal","edge","flow","lk")),
                  "pixel-level rerun disagrees")
    return dict(edge_in=play.first_signal(events,"edge"),flow_in=play.first_signal(events,"lk"),
                edge_out=play.first_signal(events,"edge","out"))


def evaluate(z,k,mode,meta,net=None):
    e.identity(z,mode,k,meta)
    events = z["evidence"]
    with e.path_context(k),e.policy.vehicle(events,mode,z["surveyed"]):
        world,car,calls = p.replay(z)
        q.score.audit_tracker(world,car,z,pixels=True)
        hints = evidence(z,net)
        xy = np.array(car.history)
        end = (len(xy)-1)*5
        danger = touch = margin = None
        if k[2]!="absent":
            truth = np.array([p.c.path(k[2],k[1],j/200) for j in range(len(xy))])
            rel = truth-xy
            def first(pad):
                return next((5*j for j,(a,b) in enumerate(zip(rel,rel[1:]),1)
                             if p.guard.geo.crosses(a,b,pad)),None)
            danger,touch = first(328.),first(294.)
            margin = round(float(np.abs(rel).max(axis=1).min())-328,3)
    actions = {}
    for j,s in enumerate(z["moving_samples"]):
        guard = s["motion"]["guard"]
        if guard["action"] in ("room","brake","clear"):
            actions[str(150*j)] = guard
    room = [int(t) for t,g in actions.items() if g["action"]=="room"]
    brake = [int(t) for t,g in actions.items() if g["action"]=="brake"]
    crossing = distance = None
    if room:
        prefix = room[0]//5
        stop = min(len(xy),prefix+180)
        forward = xy[prefix:stop,0]
        negative = np.flatnonzero(np.diff(forward)<-.025)
        if len(negative):
            crossing = int(negative[0]+1)*5
        distance = round(float(forward[0]-forward.min()),3)
    return dict(**hints,actions=actions,room=room,brake=brake,reverse_latency_ms=crossing,
            retreat_mm=distance,end_ms=end,reason=z["end_reason"],guard_ms=danger,margin=margin,
            contact=z["end_reason"]=="contact" or touch is not None,
            clear=end==1950 and danger is None and touch is None,
            progress=round(300.-math.dist(xy[-1],[750.,1000.]),3) if end==1950 else None,
            end_xy=xy[-1].round(4).tolist(),fixes=[c["now_ms"] for c in calls if c["new_fix"]])


def summaries(group):
    out = {}
    for mode in e.policy.MODES:
        results = [v[mode] for v in group]
        gains = [v[mode]["progress"]-v["watch"]["progress"] for v in group
                 if v[mode]["clear"] and v["watch"]["clear"]]
        gaps = [v["margin"] for v in results if v["margin"] is not None]
        out[mode] = dict(n=len(results),clear=sum(v["clear"] for v in results),
               contact=sum(v["contact"] for v in results),min_margin=min(gaps,default=None),
               has_fix=sum(bool(v["fixes"]) for v in results),total_fixes=sum(len(v["fixes"]) for v in results),
               triggered=sum(bool(v["brake"] or v["room"]) for v in results),
               requested=sum(bool(v["room"]) for v in results),
               reversed=sum(v["reverse_latency_ms"] is not None for v in results),
               edge_in=sum(v["edge_in"] is not None for v in results),
               flow_in=sum(v["flow_in"] is not None for v in results),
               reasons=dict(Counter(v["reason"] for v in results)),
               gained=sum(v[mode]["clear"] and not v["watch"]["clear"] for v in group),
               lost=sum(not v[mode]["clear"] and v["watch"]["clear"] for v in group),
               clear_pairs=len(gains),delta_mm=round(sum(gains)/len(gains),3) if gains else None)
    return out


def verified(folder):
    # protocol.files pins scripts. finished.files indexes the compressed recordings.
    recorded = json.loads((folder/"finished.json").read_bytes())
    meta = json.loads((folder/"protocol.json").read_bytes())
    files = recorded["files"]
    check(meta==e.protocol() and recorded==dict(meta,files=files),"changed inputs")
    check(set(files)=={e.name(folder,m,k).name for _,k in e.cases() for m in e.policy.MODES},"case mismatch")
    return meta,files


def report(folder=e.data.ROOT/"matches",pixels=False):
    manifest = folder/"finished.json"
    meta,files = verified(folder)
    net = VisibleBox() if pixels else None
    if net is not None:
        check(net.digest==meta["edge"],"different model")
    groups,table,paired = defaultdict(list),{},{}
    for i,(group,k) in enumerate(e.cases()):
        runs.resources()
        row = table[runs.key(k)] = {}
        for mode in e.policy.MODES:
            path = e.name(folder,mode,k)
            check(runs.digest(path)==files[path.name],"changed capture")
            z = runs.unpack(path)
            result = row[mode] = evaluate(z,k,mode,meta,net)
            if mode=="watch":
                parent = z
            else:
                t = min(result["room"]+result["brake"],default=len(z["paired"])*150)
                q.score.compare(parent,z,t//150)
                check([a for a in parent["evidence"] if a["ready"]<=t]==
                      [a for a in z["evidence"] if a["ready"]<=t],"unpaired evidence")
            if k[2]=="continue":
                paired[mode] = z
            elif k[2]=="return":
                base = paired.pop(mode)
                turn = lambda v:[a for a in v["evidence"] if a["ready"]<=600]
                q.score.compare(base,z,4)
                check(turn(base)==turn(z),"pre-turn discrepancy")
        groups[group+"_"+k[2]].append(row)
        if i%6==5:
            print(i+1,group,flush=True)
    check(not paired,"unpaired opening")
    totals = {group:summaries(values) for group,values in groups.items()}
    return dict(manifest=runs.digest(manifest),script=runs.digest(Path(__file__)),source="synthetic",
                sent_frames=0,totals=totals,table=table)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path,nargs="?",default=e.data.ROOT/"matches")
    cli.add_argument("--onnx",action="store_true")
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    obj = report(args.folder,args.onnx)
    target = args.folder.parent/"score.json"
    if args.save:
        p.c.write(target,obj,False)
    check(obj==json.loads(target.read_bytes()),"summary drift")
    for g in obj["totals"]:
        print(g,[(k,v["clear"],v["contact"],v["requested"],v["delta_mm"]) for k,v in obj["totals"][g].items()])
