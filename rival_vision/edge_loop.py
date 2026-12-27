"""Closed-loop counterfactuals with actual image recomputation after every movement."""
from argparse import ArgumentParser
from contextlib import nullcontext
from functools import partial
import gc
import gzip
import json
from pathlib import Path
from time import monotonic

import cv2

from hardware_v3.stop.log import check
from . import edge_policy as policy,edge_play as play
from .edge_view import VisibleBox

q,p,runs,turn,data = play.q,play.p,play.runs,play.turn,play.data
NEW = tuple((8240000+i,(415,445,510)[i%3]) for i in range(12))


def cases():
    for group,items in (("reference",play.STARTS),("new",NEW),("weak",play.STARTS[:1])):
        for seed,dx in items:
            for arm in p.c.ARMS:
                yield group,(seed,dx,arm,"watch","weak" if group=="weak" else "fixed")
    for seed in (8241000,8241001):
        yield "empty",(seed,475,"absent","watch","fixed")


def protocol():
    meta = q.protocol(q.ROOT)
    return dict(source="synthetic",turn_deg=5.,added_ms=play.EXTRA_MS,
                cases={runs.key(k):g for g,k in cases()},modes=list(policy.MODES),
                parent=runs.digest(q.ROOT/"matches"/"finished.json"),
                weights=meta["configs"]["near"][0],edge=json.loads((data.ROOT/"model"/"fit.json").read_bytes())["onnx"],
                files={f:runs.digest(Path(__file__).with_name(f+".py")) for f in
                       ("edge_loop","edge_policy","edge_signal","edge_view","edge_flow","edge_play",
                        "edge_data","quality_turn","quality_stress")})


def path_context(k):
    return (p.m.override(p.c,"path",partial(turn.path,5.)) if k[2]=="return" else nullcontext())


def name(folder,mode,k):
    return q.filename(folder,mode,k)


def identity(z,mode,k,meta):
    runs.identity(z,k,meta["weights"])
    check(z["mode_trial"]==mode and z["edge_model"]==meta["edge"] and
          z["surveyed"] is (mode=="room") and z["inward"]==(5. if k[2]=="return" else 0.),
          "wrong experimental setup")


def capture(folder=data.ROOT/"matches",resume=False):
    meta = protocol()
    check(folder.exists()==resume and not (folder/"finished.json").exists(),"fresh or incomplete run required")
    if not resume:
        p.c.write(folder/"protocol.json",meta,False)
    check(json.loads((folder/"protocol.json").read_bytes())==meta,"protocol changed")
    net = VisibleBox()
    files = {}
    start = monotonic()
    with p.c.closed_loop.models() as root,q.experiment(q.ROOT,"near"):
        for group,k in cases():
            gc.collect()
            runs.resources()
            with path_context(k):
                parent = None
                for mode in policy.MODES:
                    file = name(folder,mode,k)
                    if file.exists():
                        check(resume,"existing trace")
                        z = runs.unpack(file)
                    else:
                        events = []
                        with policy.capture(net,events),policy.vehicle(events,mode,mode=="room"):
                            trial = p.record(root,*k)
                        raw = json.dumps(dict(trial,mode_trial=mode,edge_model=net.digest,
                                     inward=5. if k[2]=="return" else 0.,surveyed=mode=="room",evidence=events),
                                     ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
                        z = json.loads(raw)
                    identity(z,mode,k,meta)
                    with policy.vehicle(z["evidence"],mode,z["surveyed"]):
                        world,car,calls = p.replay(z)
                        q.score.audit_tracker(world,car,z,pixels=True)
                    actions = [j*150 for j,s in enumerate(z["moving_samples"])
                               if s["motion"]["guard"]["action"] in ("room","brake")]
                    if parent is None:
                        parent = z
                    else:
                        n = actions[0]//150 if actions else len(z["paired"])
                        q.score.compare(parent,z,n)
                        if not actions:
                            check(z["moving_samples"]==parent["moving_samples"],"non-trigger drift")
                    if not file.exists():
                        with file.open("xb") as f:
                            f.write(gzip.compress(raw,compresslevel=5,mtime=0))
                    files[file.name] = runs.digest(file)
                    print(len(files),k[0],k[2],mode,actions,z["end_reason"],round(car.xy[0],1),
                          round(monotonic()-start,1),flush=True)
    p.c.write(folder/"finished.json",dict(meta,files=files),False)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path,nargs="?",default=data.ROOT/"matches")
    cli.add_argument("--resume",action="store_true")
    cv2.setNumThreads(1)
    capture(**vars(cli.parse_args()))
