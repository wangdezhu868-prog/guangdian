"""Collect or verify phased stereo, UART and MCU trajectories. No hardware."""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from contextlib import nullcontext
import gc
import gzip
import json
from pathlib import Path
from time import monotonic

import cv2

from hardware_v3.stop.log import check
from . import phase_loop as lab, phase_score as score

p, q, e = lab.p, lab.q, lab.edge
runs = e.runs
ROOT = e.data.ROOT.parent/"phase"
STARTS = ((8130000,415),(8240006,415))
# Distinct, fixed before evaluating the new controller.
HELD = tuple((8360000+i,(415,445,510)[i%3]) for i in range(12))


def design():
    for seed,dx in STARTS:
        for clock in lab.CLOCKS:
            for mode in lab.gate.MODES:
                for arm in p.c.ARMS:
                    yield "pair",(seed,dx,arm,"watch","fixed"),clock,mode
    for seed,dx in HELD:
        for clock in ("nominal","dispatch"):
            for mode in ("watch","brake","zone","host"):
                for arm in p.c.ARMS:
                    yield "held",(seed,dx,arm,"watch","fixed"),clock,mode
    for seed in (8361000,8361001):
        for mode in ("watch","brake","zone","host"):
            yield "empty",(seed,475,"absent","watch","fixed"),"nominal",mode


def title(k,clock,mode):
    return f"{runs.key(k)}_{clock}_{mode}"


def spec():
    old = e.protocol()
    check(old==json.loads((e.data.ROOT/"matches"/"protocol.json").read_bytes()), "incompatible parent")
    names = ("phase_run","phase_loop","phase_score","phase_gate","phase_wire",
             "edge_shadow","front_shadow","live_shadow","edge_flip")
    return dict(source="synthetic",sent_frames=0,angle=5,weights=old["weights"],edge=old["edge"],
                scripts={name:runs.digest(Path(__file__).with_name(name+".py")) for name in names},
                parent=runs.digest(e.data.ROOT/"joint.json"), clocks={k:list(v) for k,v in lab.CLOCKS.items()},
                cases={title(k,c,m):group for group,k,c,m in design()})


def packed(z):
    return json.dumps(z,allow_nan=False,separators=(",",":"),ensure_ascii=False).encode()


def anchor(z):
    """Reproduce both 415 mm anchors using all actual callbacks."""
    mode = z["mode"]
    if z["clock"]!="nominal" or mode not in ("watch","brake","stock","mcu"):
        return
    k = z["key"]
    folder = e.data.ROOT/("flip" if mode=="mcu" else "matches")
    old = runs.unpack(e.name(folder,{"stock":"room","mcu":"flip"}.get(mode,mode),k))
    for name in ("rows","commit_heads"):
        check(lab.fingerprint(z["trace"][name])==lab.fingerprint(old[name]), "different anchor "+name)
    check(len(old["moving_samples"])==len(z["samples"]) and z["reason"]==old["end_reason"],"anchor cutoff")
    for s,ref in zip(z["samples"],old["moving_samples"],strict=True):
        check(ref["cmd"]==s["cmd"],"changed anchor command")
        for name in ("applied","wire_body","odom_mm","initial_m_s"):
            check(ref["motion"][name]==s["motion"][name],"different anchor "+name)
        for name in ("field_targets_mm_s","sampled_body"):
            buf = ref["motion"][name]
            check(buf==s["motion"][name][:len(buf)],"changed sampled trajectory")


def same_opening(a,b):
    # Compare only evidence captured by 500 ms. A later exposure can affect a
    # decision only once its primary result has been committed.
    prefix = lambda z:[v for v in z["packets"] if v["ms"]<=500]
    check(prefix(a)==prefix(b),"different crossing prefix")
    next_ready = min(v["ready"] for v in a["packets"] if v["ms"]>500 and v["pair"])
    n = (next_ready+149)//150
    check(lab.fingerprint(a["trace"]["rows"][:n])==lab.fingerprint(b["trace"]["rows"][:n])
          and a["samples"][:n]==b["samples"][:n], "different commands before distinguishing evidence")


def summaries(table):
    bins = defaultdict(list)
    for group,k,clock,mode in design():
        bins[(group,k[2],clock,mode)].append((table[title(k,clock,mode)],table[title(k,clock,"watch")]))
    totals = {}
    for (group,arm,clock,mode),pairs in bins.items():
        advances = [a["progress"]-b["progress"] for a,b in pairs if a["clear"] and b["clear"]]
        cases = [a for a,b in pairs]
        history = [h for a in cases for h in a["history"].values() if h["historical"]]
        totals.setdefault("_".join((group,arm,clock)),{})[mode] = dict(
            n=len(cases),clear=sum(a["clear"] for a in cases),contact=sum(a["contact"] for a in cases),
            gained=sum(a["clear"] and not b["clear"] for a,b in pairs),
            lost=sum(not a["clear"] and b["clear"] for a,b in pairs),
            reasons=dict(Counter(a["reason"] for a in cases)), triggered=sum(bool(a["room"]) for a in cases),
            historical=len(history),admitted=sum(h["admitted"] for h in history),
            progress_pairs=len(advances), delta=round(sum(advances)/len(advances),3) if advances else None)
    return totals


def run(dest, *, generate=False, resume=False, rerun=False, smoke=False):
    cv2.setNumThreads(1)
    folder = dest/"matches"
    protocol = folder/"protocol.json"
    final = dest/"score.json"
    meta = spec()
    if generate:
        check(not final.exists() and folder.exists()==resume, "fresh or unfinished capture required")
        if not resume:
            p.c.write(protocol,meta,False)
    if not smoke:
        check(json.loads(protocol.read_bytes())==meta,"changed protocol")
    if not generate and not smoke:
        baseline = json.loads(final.read_bytes())
        check(set(baseline["files"])==set(meta["cases"]),"case list changed")
    actual = generate or rerun or smoke
    counts,table = {},{}
    net = e.VisibleBox() if actual else None
    start = monotonic()
    sibling = None
    memo = {} if generate else None
    with (p.c.closed_loop.models() if actual else nullcontext(None)) as root,q.experiment(q.ROOT,"near"):
        for group,k,clock,mode in design():
            if smoke and not (k[0]==8130000 and clock in ("nominal","pair_late","edge_late","dispatch")
                    and mode in (("stock","host","mcu") if clock=="nominal" else ("host",))):
                continue
            runs.resources()
            name = title(k,clock,mode)
            path = folder/(name+".json.gz")
            with e.path_context(k):
                fresh = generate and not path.exists()
                if not smoke and not fresh:
                    check(not generate or resume,"existing trace")
                    if not generate:
                        check(runs.digest(path)==baseline["files"][name],"changed recording")
                    z = runs.unpack(path)
                if fresh or rerun or smoke:
                    raw = packed(lab.record(root,net,k,clock,mode,memo))
                    if rerun and not smoke:
                        check(json.loads(raw)==z,"online replay mismatch")
                    z = json.loads(raw)
                check(z["key"]==list(k) and z["mode"]==mode and z["clock"]==clock, "wrong case")
                item = table[name] = score.measure(z,pixels=True)
                if group=="pair":
                    anchor(z)
                if k[2]=="continue":
                    sibling = z
                elif k[2]=="return":
                    same_opening(sibling,z)
                    sibling = None
                if fresh:
                    with path.open("xb") as f:
                        f.write(gzip.compress(raw,compresslevel=5,mtime=0))
                if not smoke:
                    counts[name] = runs.digest(path)
                if smoke or len(table)%8==0:
                    print(len(table),name,item["room"],item["margin"],item["reversal"],
                          round(monotonic()-start,1),flush=True)
                if len(table)%2==0:
                    gc.collect()
    if smoke:
        return
    check(sibling is None,"unpaired cases")
    output = dict(protocol=runs.digest(protocol),files=counts,table=table,
                  totals=summaries(table),sent_frames=0)
    if generate:
        p.c.write(final,output,False)
    check(json.loads(final.read_bytes())==output,"result drift")
    for name,line in output["totals"].items():
        print(name,[(m,r["clear"],r["contact"],r["delta"]) for m,r in line.items()])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path,nargs="?",default=ROOT)
    group = parser.add_mutually_exclusive_group()
    for name in ("generate","rerun","smoke"):
        group.add_argument("--"+name,action="store_true")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    check(not args.resume or args.generate,"--resume requires --generate")
    run(**vars(args))
