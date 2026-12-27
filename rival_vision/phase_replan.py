"""One-shot changes to a local detour; re-render all future camera inputs.

The base policy, route, safety checks and timing are unchanged. The proposed
commands are for synthetic replay only. No evidence of physical clearance.
"""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
from statistics import mean
from time import monotonic
from unittest.mock import patch

import cv2

from . import phase_steer as st

run,lab = st.run,st.run.lab
check,data = st.check,st.data
Original = lab.gate.Decision
OUT = run.ROOT/"replan.json"
METHODS = ("pause","wait_out","straight")


def gate(method):
    check(method in METHODS,"unknown method")

    class Decision(Original):
        acted = False

        def decide(self,now,row,cmd,state,rear):
            applied,event = super().decide(now,row,cmd,state,rear)
            if self.acted or event["action"]!="native" or applied!=cmd:
                return applied,event
            info = st.candidate(row,dict(cmd=cmd,motion=dict(applied=applied,guard=event)))
            if not info or info["target"]!=st.lane.TARGET:
                return applied,event
            if method!="pause":
                ev = st.evidence(dict(packets=self.packets.values()),now,info["side"])
                if not ev["inner_out"]:
                    return applied,event
            if method=="straight":
                car = row["policy_execution"]["route_input"]["car_v2"]
                new = st.pulse.scout_command(car,info["target"])
            else:
                new = st.pulse.ZERO.copy()
            self.acted = True
            return new,dict(event,action=method)

    return Decision


def evaluate(z,method):
    """Find the first change on a recorded prefix without using score labels."""
    packets = {x["ms"]:x for x in z["packets"]}
    controller = gate(method)(z["mode"],packets,surveyed=z["surveyed"])
    for i,s in enumerate(z["samples"]):
        t = 150*i
        row = z["trace"]["rows"][i]
        pair = lab.gate.packet_at(packets,row["observation"],t)
        cmd,ev = controller.decide(t,row,s["cmd"],None,bool(pair and pair["rear"]))
        if ev["action"]==method:
            return i,cmd
        check(s["motion"]["guard"]==ev and s["motion"]["applied"]==cmd,"changed unmodified control")
    return None


def rerender(root,net,memo,z,k,clock,mode,method,change):
    index,cmd = change
    with run.e.path_context(k),patch.object(lab.gate,"Decision",gate(method)):
        changed = json.loads(run.packed(lab.record(root,net,k,clock,mode,memo)))
        item = run.score.measure(changed,pixels=True)
    check(changed["samples"][:index]==z["samples"][:index]
          and changed["trace"]["rows"][:index+1]==z["trace"]["rows"][:index+1]
          and changed["samples"][index]["motion"]["applied"]==cmd
          and item["actions"][str(index*150)]==method,"unmatched action prefix")
    # All earlier images and this decision's exposure set must be identical.
    def hashes(rec):
        return {p["ms"]:p["front_hash"] for p in rec["packets"]}
    a,b = hashes(z),hashes(changed)
    check(all(b.get(t)==a[t] for t in a if t<=150*index),"changed exposure before action")
    return dict(index=index,command=cmd,score=item,trace=lab.fingerprint(changed),
                different_images=sum(a[t]!=b[t] for t in a.keys()&b.keys()))


def paired(rows,arm,method):
    pairs = [(r["base"],r[method]["score"]) for r in rows.values() if r["arm"]==arm and r[method]]
    progress = [b["progress"]-a["progress"] for a,b in pairs if a["clear"] and b["clear"]]
    return dict(n=len(pairs),progress_pairs=len(progress),
                delta_mm=round(mean(progress),3) if progress else None,
                clear=[sum(p[i]["clear"] for p in pairs) for i in (0,1)],
                contact=[sum(p[i]["contact"] for p in pairs) for i in (0,1)],
                added=sum(not a["contact"] and b["contact"] for a,b in pairs),
                saved=sum(a["contact"] and not b["contact"] for a,b in pairs))


def study(smoke=False):
    cv2.setNumThreads(1)
    source = run.ROOT/"score.json"
    score = json.loads(source.read_bytes())
    manifest = run.ROOT/"matches"/"protocol.json"
    check(score["protocol"]==data.digest(manifest) and json.loads(manifest.read_bytes())==run.spec(),
          "changed source")
    rows,memo = {},{}
    started = monotonic()
    net = run.e.VisibleBox()
    count = 0
    with run.p.c.closed_loop.models() as root,run.q.experiment(run.q.ROOT,"near"):
        for group,k,clock,mode in run.design():
            if smoke and (k[0]!=8130000 or clock!="nominal" or mode!="watch"):
                continue
            run.runs.resources()
            name = run.title(k,clock,mode)
            path = manifest.parent/(name+".json.gz")
            check(score["files"][name]==data.digest(path),"changed archive")
            z = run.runs.unpack(path)
            entry = rows[name] = dict(group=group,arm=k[2],mode=mode,clock=clock,base=score["table"][name])
            for method in METHODS:
                change = evaluate(z,method)
                entry[method] = None
                if change is not None:
                    entry[method] = rerender(root,net,memo,z,k,clock,mode,method,change)
                    count += 1
                    if count%8==0:
                        print(name,count,round(monotonic()-started,1),flush=True)
                        gc.collect()
    check(len(rows)==(2 if smoke else 424),"incomplete grid")
    summary = {}
    for label in ("all","held"):
        subset = {k:r for k,r in rows.items() if label=="all" or r["group"]==label}
        summary[label] = {arm:{method:paired(subset,arm,method) for method in METHODS}
                          for arm in ("continue","return","absent")}
    return dict(source=data.digest(source),script=data.digest(Path(__file__)),steering=data.digest(Path(st.__file__)),
                sent_frames=0,rerendered=count,rows=rows,summary=summary)


if __name__=="__main__":
    cli = ArgumentParser()
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--save",action="store_true")
    args = cli.parse_args()
    result = study(args.smoke)
    print(result["summary"],flush=True)
    if not args.smoke:
        data.verify(result,OUT,args.save)
