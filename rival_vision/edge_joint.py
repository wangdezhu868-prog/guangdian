"""Replay one causal controller across both the initial-miss and confirmed cases.

Select a source trace from the first pre-action prefix only. Verify every
subsequent command and motion against the combined controller. An unseen
divergence must fail, never splice post-action frames from another rollout.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2

from hardware_v3.stop.log import check
from . import edge_stop as stop,edge_score as score

e,p,q,runs = score.e,score.p,score.q,score.runs
BASE = e.policy.Response


class Joint(BASE):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.holding = False

    def decide(self,now,row,cmd,state,rear):
        response,ev = super().decide(now,row,cmd,state,rear)
        if self.last is None and ev["action"]=="native" and 300<=now<600:
            self.holding |= stop.notice(self.events,now)
            if self.holding:
                return e.policy.ZERO.copy(),dict(ev,action="brake")
        return response,ev


def selects_early(z):
    # 300 ms is the first instant at which two primary images can exist.
    rows = z["rows"]
    check(len(rows)>3,"insufficient prefix")
    if any((row["policy_use"] or {}).get("fix") for row in rows[:3]):
        return False
    return stop.notice([v for v in z["evidence"] if v["ready"]<=300],300)


def replay(parent,branch,mode):
    gate = Joint("stale",branch["evidence"],mode,mode=="room")
    # The two complete exposures preceding the choice and all their extra
    # observations must match. Future labels never enter the gate.
    q.score.compare(parent,branch,2)
    earlier = lambda z:[v for v in z["evidence"] if v["ready"]<=300]
    check(earlier(parent)==earlier(branch),"changed prefix")
    for i,s in enumerate(branch["moving_samples"]):
        paired = branch["paired"][i-1] if i else None
        rear = paired is not None and any(v["camera"]=="rear" for v in paired["detections"])
        command,event = gate.decide(i*150,branch["rows"][i],s["cmd"],paired and paired["state"],rear)
        check(s["motion"]["applied"]==command and s["motion"]["guard"]==event,
              "recapture needed after divergence at "+str(150*i))


def report(dest=e.data.ROOT):
    main,stopdir = dest/"matches",dest/"stop"
    meta,hashes = score.verified(main)
    alt = json.loads((stopdir/"summary.json").read_bytes())
    check(alt["source"]==runs.digest(dest/"score.json") and alt["script"]==runs.digest(Path(stop.__file__)),
          "missing stop evidence")
    table,groups = {},{}
    for group,k in e.cases():
        runs.resources()
        f = e.name(main,"watch",k)
        check(hashes[f.name]==runs.digest(f),"changed prefix")
        base = runs.unpack(f)
        early = selects_early(base)
        row = dict(early=early,watch=score.evaluate(base,k,"watch",meta))
        for mode in ("brake","room"):
            if early:
                f = e.name(stopdir,"edge",k)
                check(alt["files"][f.name]==runs.digest(f),"changed stop")
            else:
                f = e.name(main,mode,k)
                check(hashes[f.name]==runs.digest(f),"changed response")
            branch = runs.unpack(f)
            replay(base,branch,mode)
            # Identity and physical replay use the actual source branch, verified
            # above against the joint controller including every wait and clear.
            with (p.m.override(e.policy,"Response",stop.Caution if early else BASE)):
                row[mode] = score.evaluate(branch,k,"edge" if early else mode,meta)
        table[runs.key(k)] = row
        groups.setdefault(group+"_"+k[2],[]).append(row)
    return dict(manifest=runs.digest(main/"finished.json"),script=runs.digest(Path(__file__)),
                source=runs.digest(stopdir/"summary.json"),sent_frames=0,table=table,
                totals={name:score.summaries(items) for name,items in groups.items()})


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=e.data.ROOT)
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    obj = report(args.dest)
    out = args.dest/"joint.json"
    if args.save:
        p.c.write(out,obj,False)
    check(json.loads(out.read_bytes())==obj,"combined result drift")
    for k in ("new_continue","new_return"):
        print(k,[(mode,result["clear"],result["contact"],result["edge_in"],result["delta_mm"])
                 for mode,result in obj["totals"][k].items()])
