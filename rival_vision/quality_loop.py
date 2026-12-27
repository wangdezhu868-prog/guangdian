"""Paired, causal closed-loop test of two camera models and velocity initializers.

Only the offline fixture is patched. Scoped overrides are single-process and
must never surround a live observer. All predictions come from CPU ONNX.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
import gc
import gzip
import json
from pathlib import Path
from time import monotonic

import cv2

from hardware_v3.stop.log import check
from . import cross_probe as p, cross_probe_run as runs, cross_probe_score as score
from . import infer, paired_fix, pipeline, velocity_init

ROOT = p.ROOT.parent/"quality"
HELD = tuple((8130000+i,(415,445,475,510)[i%4]) for i in range(12))
OPTIONS = {"base":(False,"native"),"near":(True,"native"),
           "wide":(True,"wide"),"two":(True,"two")}


def cases():
    for k in runs.design():
        if k[3]=="watch":
            yield ("empty" if k[2]=="absent" else "weak" if k[4]=="weak" else
                   "reference" if k[:2]==runs.ORIGINAL else "prior"), k
    for seed,dx in HELD:
        for rival in p.c.ARMS:
            yield "held", (seed,dx,rival,"watch","fixed")
    for seed in range(8131000,8131004):
        yield "empty_new",(seed,475,"absent","watch","fixed")


@contextmanager
def experiment(dest,option):
    replacement,kind = OPTIONS[option]
    folder = dest/"model" if replacement else infer.DEFAULT

    def tracker(planes,*,centers,min_score,sigma_accel):
        check(sigma_accel==4500. and min_score==p.THRESHOLD,"tracker parameters")
        return velocity_init.make(kind,planes,centers,min_score)

    def detector(*,threads):
        check(threads==1,"unexpected thread count")
        return infer.GroundDetector(folder,threshold=p.THRESHOLD,threads=1)

    # Change the constructor and the hash captured by observe_stack together.
    with (p.m.override(p.c.closed_loop,"GroundDetector",detector),
          p.m.override(paired_fix,"RIVAL_MODEL",folder),
          p.m.override(pipeline,"RivalTracker",tracker),
          p.m.override(score,"RivalTracker",tracker)):
        yield


def protocol(dest):
    old = p.ROOT/"matches"/"finished.json"
    original = json.loads(old.read_bytes())
    del original["files"]
    check(original==runs.protocol(),"changed parent benchmark")
    baseline = original["models"]
    model = dest/"model"/"fit.json"
    fit = json.loads(model.read_bytes())
    tuned = dict(baseline,rival=fit["hashes"]["foot.onnx"])
    check(tuned!=baseline and fit["threshold"]==p.THRESHOLD,"model or threshold")
    return dict(parent=runs.digest(old),fit=runs.digest(model),threshold=p.THRESHOLD,
                inputs={s:runs.digest(Path(__file__).with_name(s+".py"))
                        for s in ("quality_loop","velocity_init","cross_probe_score")},
                configs={k:[tuned if b else baseline,v] for k,(b,v) in OPTIONS.items()},
                samples={runs.key(k):group for group,k in cases()})


def filename(folder,option,k):
    return folder/(option+"_"+runs.key(k)+".json.gz")


def verify(z,k,option,meta):
    runs.identity(z,k,meta["configs"][option][0])
    check(z["treatment"]==option,"changed treatment")
    return score.measure(z,pixels=True)


def capture(dest=ROOT,resume=False):
    folder = dest/"matches"
    meta = protocol(dest)
    parent = p.ROOT/"matches"
    previous = json.loads((parent/"finished.json").read_bytes())["files"]
    check(folder.exists()==resume and not (folder/"finished.json").exists(),"expected fresh or partial capture")
    if resume:
        check(json.loads((folder/"protocol.json").read_bytes())==meta,"changed design")
    else:
        p.c.write(folder/"protocol.json",meta,False)
    files = {}
    start = monotonic()
    with p.c.closed_loop.models() as root:
        for opt in OPTIONS:
            with experiment(dest,opt):
                first = None
                for group,k in cases():
                    path = filename(folder,opt,k)
                    if len(files)%5==0:
                        gc.collect()
                        runs.resources()
                    if path.exists():
                        check(resume,"unexpected existing trace")
                        z = runs.unpack(path)
                        verify(z,k,opt,meta)
                    else:
                        if opt=="base" and group not in ("held","empty_new"):
                            src = parent/(runs.key(k)+".json.gz")
                            check(previous[src.name]==runs.digest(src),"corrupt parent")
                            data = runs.unpack(src)
                        else:
                            data = p.record(root,*k)
                        raw = json.dumps(dict(data,treatment=opt),allow_nan=False,separators=(",",":")).encode()
                        z = json.loads(raw)
                        verify(z,k,opt,meta)
                        with path.open("xb") as stream:
                            stream.write(gzip.compress(raw,compresslevel=5,mtime=0))
                    if k[2]=="continue":
                        first = z
                    elif k[2]=="return":
                        score.compare(first,z,4)
                        first = None
                    files[path.name] = runs.digest(path)
                    if len(files)%10==0 or len(files)<3:
                        print(len(files),opt,group,z["end_reason"],round(monotonic()-start,1),flush=True)
                check(first is None,"unpaired crossing")
    p.c.write(folder/"finished.json",dict(meta,files=files),False)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=ROOT)
    cli.add_argument("--resume",action="store_true")
    cv2.setNumThreads(1)
    capture(**vars(cli.parse_args()))
