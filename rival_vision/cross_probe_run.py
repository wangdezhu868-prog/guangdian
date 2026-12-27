"""Paired closed-loop captures for the no-fix opening. CPU ONNX with a synthetic clock."""
from argparse import ArgumentParser
import ctypes
import gc
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

from hardware_v3.stop.log import check
from . import cross_probe as p

ORIGINAL=(726161,475)
NEW=tuple((738900+i,475) for i in range(1,6))+((738906,415),(738907,510))
EMPTY=(738908,738909)
WEAK=(ORIGINAL,NEW[-2])
PARTIAL=("native","wait","watch","recover")
HOME=Path(__file__).resolve().parents[1]


def design():
    for seed,dx in (ORIGINAL,*NEW):
        for rival in p.c.ARMS:
            for arm in p.ARMS:
                yield seed,dx,rival,arm,"fixed"
    for seed,dx in WEAK:
        for rival in p.c.ARMS:
            for arm in PARTIAL:
                yield seed,dx,rival,arm,"weak"
    for seed in EMPTY:
        for arm in p.ARMS:
            yield seed,475,"absent",arm,"fixed"


def key(k):
    return "_".join(str(v) for v in k)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protocol():
    files=["rival_vision/"+s+".py" for s in ("front_probe","cross_probe","cross_probe_run","cross_drive",
           "crossing","live_shadow","closed_loop","paired_fix","scenes","moving_clock","moving_view",
           "cross_guard","pipeline","infer","gold_clock")]
    files.extend(["hardware_v3/rival/tracker.py","hardware_v3/electronics/gmr.py","strategy_v2/mini_grip_ref.py",
                  "strategy_v2/mini_heartbeat.py","strategy_v2/mini_push.py","vision_net/infer.py"])
    reference=HOME/"rival_vision/results/cross_drive/matches/summary.json"
    return dict(version=1,source="synthetic",device="CPUExecutionProvider",sent_frames=0,
                arms={k:list(v) for k,v in p.ARMS.items()},modes=p.MODES,threshold=p.THRESHOLD,
                cases=[key(k) for k in design()],sha256={s:digest(HOME/s) for s in files},
                models=json.loads((reference.parent/"free_return_native.json").read_bytes())["weights"])


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def identity(data,k,weights):
    check(tuple(data[j] for j in ("seed","dx","rival","arm","mode"))==k and
          data["weights"]==weights and data["source"]=="synthetic" and not data["sent_frames"],
          "wrong replay identity")


def resources():
    if os.name=="nt":
        class Info(ctypes.Structure):
            _fields_=[("size",ctypes.c_uint32),("load",ctypes.c_uint32),
                      ("total",ctypes.c_uint64),("free",ctypes.c_uint64),("other",ctypes.c_uint64*5)]
        status=Info(size=ctypes.sizeof(Info))
        check(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) and
              status.free>1000*1024**2,"suspend for memory pressure")


def run(dest,resume=False):
    meta=protocol()
    check(dest.exists()==resume and not (dest/"finished.json").exists(),"expected unused or unfinished folder")
    if resume:
        check(json.loads((dest/"protocol.json").read_bytes())==meta,"changed design")
    else:
        p.c.write(dest/"protocol.json",meta,False)
    index={}
    start=monotonic()
    with p.c.closed_loop.models() as root:
        for i,k in enumerate(design()):
            path=dest/(key(k)+".json.gz")
            if path.exists():
                check(resume,"unexpected existing replay")
                z=unpack(path)
                identity(z,k,meta["models"])
                p.replay(z)
            else:
                if not i%4:
                    gc.collect()
                    resources()
                data=p.record(root,*k)
                raw=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":")).encode()
                z=json.loads(raw)
                identity(z,k,meta["models"])
                world,car,calls=p.replay(z)
                p.c.crossing_judge.verify_frames(world,z,p.m.BEGIN,p.m.MS)
                with path.open("xb") as out:
                    out.write(gzip.compress(raw,compresslevel=5,mtime=0))
                if i<16 or i%8==7:
                    print(i+1,key(k),z["end_reason"],[q["now_ms"] for q in calls if q["new_fix"]],
                          [int(round(x)) for x in car.xy],round(monotonic()-start,1),flush=True)
                del data
            index[path.name]=digest(path)
    p.c.write(dest/"finished.json",dict(meta,files=index),False)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=p.ROOT/"matches")
    cli.add_argument("--resume",action="store_true")
    run(**vars(cli.parse_args()))
