"""Only stop on side evidence when the primary track has never confirmed.

Compare against both the parent and an unconditional 300 ms no-fix brake.
Replay identical commands once. Never allow side evidence to start motion.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
import gzip
import json
from pathlib import Path

import cv2

from hardware_v3.stop.log import check
from . import edge_score as score

e,p,q,runs = score.e,score.p,score.q,score.runs
MODES = ("edge","timer")


def notice(events,now):
    if not 300<=now<600:
        return False
    a,b = [e.policy.latest(events,t) for t in (now-150,now)]
    return bool(a and b and a["proposal"] and b["proposal"] and b["edge"]
                and b["edge"]["phase"]=="out")


class Caution(p.Brake):
    def __init__(self,style,events,mode,surveyed=False):
        super().__init__(style)
        check(style=="stale" and mode in MODES and not surveyed,"stop only")
        self.mode,self.events,self.hold = mode,events,False

    def decide(self,now,row,cmd,state,rear):
        normal,ev = super().decide(now,row,cmd,state,rear)
        if ev["action"]=="native" and self.last is None and 300<=now<600:
            self.hold |= self.mode=="timer" or notice(self.events,now)
            if self.hold:
                return e.policy.ZERO.copy(),dict(ev,action="brake")
        return normal,ev


def onset(parent,mode):
    gate = Caution("stale",parent["evidence"],mode)
    for i,m in enumerate(parent["moving_samples"]):
        _,ev = gate.decide(i*150,parent["rows"][i],m["cmd"],None,False)
        if ev["action"]=="brake":
            return i
    return None


def alternative(root,net,folder,mode,k,info):
    file = e.name(folder,mode,k)
    if root is not None:
        events = []
        with e.policy.capture(net,events),e.policy.vehicle(events,mode):
            trial = p.record(root,*k)
        raw = json.dumps(dict(trial,mode_trial=mode,edge_model=net.digest,surveyed=False,
                        evidence=events,inward=5. if k[2]=="return" else 0.),
                        separators=(",",":"),allow_nan=False).encode()
        with file.open("xb") as stream:
            stream.write(gzip.compress(raw,compresslevel=5,mtime=0))
    info[file.name] = runs.digest(file)
    return runs.unpack(file)


def run(dest=e.data.ROOT,generate=False):
    folder = dest/"stop"
    home = dest/"matches"
    meta,hashes = score.verified(home)
    source = json.loads((dest/"score.json").read_bytes())
    check(source["manifest"]==runs.digest(home/"finished.json") and
          source["script"]==runs.digest(Path(score.__file__)),"unverified scores")
    spec = dict(source=runs.digest(dest/"score.json"),script=runs.digest(Path(__file__)),modes=list(MODES))
    if generate:
        check(not folder.exists(),"fresh output required")
        p.c.write(folder/"protocol.json",spec,False)
    check(spec==json.loads((folder/"protocol.json").read_bytes()),"protocol drift")
    files,table,twins = {},{},{}
    net = e.VisibleBox() if generate else None
    groups = {}
    with (p.c.closed_loop.models() if generate else nullcontext(None)) as root, q.experiment(q.ROOT,"near"), \
            p.m.override(e.policy,"Response",Caution):
        for group,k in e.cases():
            runs.resources()
            f = e.name(home,"watch",k)
            check(runs.digest(f)==hashes[f.name],"changed parent")
            parent = runs.unpack(f)
            key = runs.key(k)
            row = table[key] = dict(watch=source["table"][key]["watch"],reuse={})
            distinct = {None:parent}
            with e.path_context(k):
                for mode in MODES:
                    tick = onset(parent,mode)
                    if tick not in distinct:
                        distinct[tick] = alternative(root,net,folder,mode,k,files)
                    z = distinct[tick]
                    if tick is not None:
                        q.score.compare(parent,z,tick)
                        check([a for a in parent["evidence"] if a["ready"]<=150*tick]==
                              [a for a in z["evidence"] if a["ready"]<=150*tick],"before intervention")
                        # The latched control after first divergence is identical
                        # for both rules. Replay the selected mode independently.
                        z = dict(z,mode_trial=mode)
                        result = score.evaluate(z,k,mode,meta)
                        check(result["brake"][0]==tick*150,"unexpected cut")
                    else:
                        result = row["watch"]
                    row[mode] = result
                    row["reuse"][mode] = distinct[tick]["mode_trial"]
                    if k[2]=="continue":
                        twins[mode] = z
                    elif k[2]=="return":
                        q.score.compare(twins.pop(mode),z,4)
            groups.setdefault(group+"_"+k[2],[]).append(row)
            if any(i is not None for i in distinct):
                print(key,row["edge"]["brake"],row["edge"]["reason"],row["edge"]["margin"],flush=True)
    check(not twins,"unpaired cases")
    totals = {}
    for key,items in groups.items():
        # Reuse the same paired outcome definitions with mode aliases.
        proxy = [dict(watch=row["watch"],brake=row["edge"],room=row["timer"]) for row in items]
        out = score.summaries(proxy)
        totals[key] = {m:out[alias] for m,alias in zip(("watch",*MODES),e.policy.MODES,strict=True)}
        print(key,[(k,v["clear"],v["contact"],v["delta_mm"]) for k,v in totals[key].items()])
    result = dict(spec,totals=totals,table=table,files=files,sent_frames=0)
    final = folder/"summary.json"
    if generate:
        p.c.write(final,result,False)
    check(json.loads(final.read_bytes())==result,"result drift")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=e.data.ROOT)
    cli.add_argument("--generate",action="store_true")
    cv2.setNumThreads(1)
    run(**vars(cli.parse_args()))
