"""Isolate the already proposed 10 ms reversal reset in simulated retreat cases."""
from argparse import ArgumentParser
from contextlib import contextmanager,nullcontext
import gc
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from hardware_v3.stop.log import check
from . import edge_score as score

e,p,q,runs = score.e,score.p,score.q,score.runs
hb = p.d.mc.hb


def cleared(wire):
    change = wire[1:,:2].astype(np.int64)*wire[:-1,:2]<0
    modified = wire.copy()
    modified[1:,:2][change] = 0
    return modified


@contextmanager
def reset_sample():
    original = hb.targets
    def targets(*args,**kwargs):
        wire,_ = original(*args,**kwargs)
        return wire,hb.gmr.replay(cleared(wire))
    with p.m.override(hb,"targets",targets):
        yield


def run(dest=e.data.ROOT,generate=False):
    home = dest/"matches"
    folder = dest/"flip"
    meta,hashes = score.verified(home)
    source = json.loads((dest/"score.json").read_bytes())
    check(source["manifest"]==runs.digest(home/"finished.json") and source["script"]==runs.digest(Path(score.__file__)),
          "changed comparison")
    spec = dict(source=runs.digest(dest/"score.json"),script=runs.digest(Path(__file__)),
                rule="only sampled sign change, each translation axis separately, no wire changes")
    if generate:
        check(not folder.exists(),"expected fresh output")
        p.c.write(folder/"protocol.json",spec,False)
    check(json.loads((folder/"protocol.json").read_bytes())==spec,"changed protocol")
    files,table,twins = {},{},{}
    net = e.VisibleBox() if generate else None
    with (p.c.closed_loop.models() if generate else nullcontext(None)) as root,q.experiment(q.ROOT,"near"):
        for group,k in e.cases():
            name = runs.key(k)
            old = source["table"][name]["room"]
            if not old["room"]:
                continue
            gc.collect()
            runs.resources()
            f = e.name(home,"room",k)
            check(runs.digest(f)==hashes[f.name],"reference mismatch")
            ref = runs.unpack(f)
            tick = old["room"][0]//150
            file = e.name(folder,"flip",k)
            with e.path_context(k),reset_sample():
                if generate:
                    log = []
                    with e.policy.capture(net,log),e.policy.vehicle(log,"room",True):
                        trial = p.record(root,*k)
                    raw = json.dumps(dict(trial,mode_trial="room",edge_model=net.digest,inward=5. if k[2]=="return" else 0.,
                                          surveyed=True,evidence=log,reset_ms=10),
                                     separators=(",",":"),allow_nan=False).encode()
                    with file.open("xb") as stream:
                        stream.write(gzip.compress(raw,compresslevel=5,mtime=0))
                files[file.name] = runs.digest(file)
                z = runs.unpack(file)
                check(z["reset_ms"]==10,"wrong reset")
                q.score.compare(ref,z,tick)
                before = lambda v:[a for a in v["evidence"] if a["ready"]<=tick*150]
                check(before(ref)==before(z) and
                      ref["moving_samples"][tick]["motion"]["applied"]==z["moving_samples"][tick]["motion"]["applied"],
                      "different state at release")
                if k[2]=="continue":
                    twins[k[:2],k[4]] = z
                elif k[2]=="return":
                    q.score.compare(twins.pop((k[:2],k[4])),z,4)
                case = score.evaluate(z,k,"room",meta,net)
            table[name] = dict(group=group,original=old,reset=case)
            print(name,case["room"],case["reverse_latency_ms"],case["margin"],case["progress"],flush=True)
    check(not twins,"missing sibling")
    result = dict(spec,files=files,table=table,sent_frames=0)
    out = folder/"summary.json"
    if generate:
        p.c.write(out,result,False)
    check(json.loads(out.read_bytes())==result,"result drift")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=e.data.ROOT)
    cli.add_argument("--generate",action="store_true")
    cv2.setNumThreads(1)
    run(**vars(cli.parse_args()))
