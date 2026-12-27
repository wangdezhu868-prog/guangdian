"""Recheck a fixed diagnostic block independently of long-run progress.

A small, completed block of paired runs can be audited while the other
experiments still await resources. No new inference, no actuator output.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
from hardware_v3.stop.log import check
from . import phase_run as run, phase_timing as timing

CLOCKS = ("nominal","dispatch","edge_late","prior10","pair_late","prior20")


def audit(dest, seed, pixels=True):
    protocol = dest/"matches"/"protocol.json"
    check(run.spec()==json.loads(protocol.read_bytes()), "protocol mismatch")
    digest = run.runs.digest
    table,hashes = {},{}
    cv2.setNumThreads(1)
    for group,k,clock,mode in run.design():
        if group!="pair" or k[0]!=seed or clock not in CLOCKS:
            continue
        name = run.title(k,clock,mode)
        file = dest/"matches"/(name+".json.gz")
        hashes[name] = digest(file)
        z = run.runs.unpack(file)
        check(z["key"]==list(k) and z["mode"]==mode and z["clock"]==clock,"wrong run")
        with run.e.path_context(k):
            item = run.score.measure(z,pixels=pixels)
            run.anchor(z)
            if k[2]=="continue":
                sibling = z
            else:
                run.same_opening(sibling,z)
                sibling = None
        usage = timing.analyze(z["trace"])
        item.update(timing={key:usage[key] for key in ("actual","delivered","candidate","fixed")})
        table.setdefault(clock,{}).setdefault(mode,{})[k[2]] = item
    check(len(hashes)==len(CLOCKS)*len(run.lab.gate.MODES)*2,"missing paired runs")
    return dict(protocol=digest(protocol),timing=digest(Path(timing.__file__)),script=digest(Path(__file__)),
                sent_frames=0,seed=seed,files=hashes,table=table)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path,nargs="?",default=run.ROOT)
    parser.add_argument("--seed",type=int,choices=[a for a,_ in run.STARTS],default=run.STARTS[0][0])
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    result = audit(args.dest,args.seed)
    file = args.dest/f"diagnostic_{args.seed}.json"
    if args.save:
        run.p.c.write(file,result,False)
    check(json.loads(file.read_bytes())==result,"diagnostic drift")
    for clock,modes in result["table"].items():
        print(clock,[(m,item["return"]["margin"],item["continue"]["progress"]) for m,item in modes.items()])
        print(modes["host"]["return"]["timing"])
