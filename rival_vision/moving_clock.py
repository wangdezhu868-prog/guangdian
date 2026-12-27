"""Close the synthetic observation loop through the original heartbeat and GMR sampling clocks."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from hashlib import sha256
import json
import math

from hardware_v3.stop.log import check
from strategy_v2 import mini_heartbeat as hb
from . import moving_view as m
from .closed_loop import heartbeat_audit

MS,BEGIN=m.MS,m.BEGIN
CASES={"ready":(True,()),"periodic":(False,()),"single":(True,(350,)),"pair":(True,(350,400))}


class ClockMotion(m.Motion):
    """Only the body target is integrated. Sensor yaw is fixed, feedback supplies enable and age."""
    def __init__(self,limit,case):
        check(limit==.30 and case in CASES,"expected the 0.30 adapter and a known clock")
        super().__init__(limit)
        self.ready,self.skip=CASES[case]
        self.rows=[]
        self.applied=[]

    def advance(self,cmd,tick,n=15):
        check(tick==len(self.rows) and 0<=n<=15,"out-of-order clock")
        preview,_=super().advance(cmd,tick,n=0)
        start=BEGIN+tick*m.STEP
        horizon=start+m.STEP
        self.rows.append(dict(decision_ns=start,preview_ns=start,preview_gate=preview["status"],
                              action=cmd["action"],request_m_s=[cmd["vx_m_s"],cmd["vy_m_s"]]))
        # A synthetic 20 Hz stream, in phase with decisions. All decisions have
        # a fresh sample. Missing feedback can affect intermediate slots only.
        times=list(range(BEGIN,horizon,50*MS))
        poses=(times,[(t,(0.,0.,0.)) for t in times])
        present=[t for t in times if (t-BEGIN)//MS not in self.skip]
        state=m.chassis.State(False,0.,0.,0.,(0,0,0),(0,0,0),12.)
        feedback=(present,[(t,state) for t in present])
        trace=heartbeat_audit(self.rows,poses,feedback,0.,BEGIN,horizon,on_ready=self.ready)["trace"]
        table=hb.schedule(trace,BEGIN,horizon)
        wire,targets=hb.targets(trace,table)
        check(len(wire)==(tick+1)*15 and self.applied==wire[:tick*15].tolist(),"noncausal gate revision")
        self.applied=wire.tolist()
        fields,positions=[],[]
        for vx,vy,w in targets[15*tick:15*tick+n]:
            check(w==0.,"unexpected yaw")
            self.body=[float(vx),float(vy)]
            step=[float(vx)*1000.,-float(vy)*1000.]
            fields.append(step)
            self.xy=[x+v*.01 for x,v in zip(self.xy,step)]
            positions.append(self.xy)
        preview.update(field_targets_mm_s=fields,end_mm=self.xy.copy(),
                       slots=[r for r in trace if start<=r["slot_ns"]<start+n*10*MS],
                       sampled_body=wire[15*tick:15*tick+n].tolist())
        return preview,positions


def factory(case):
    return partial(ClockMotion,case=case)


def compare_case(ref,trial):
    """Take the first change of each observable at its actual sample time."""
    times={}
    peak=0.
    def record(key,when,u,v):
        if u!=v:
            times.setdefault(key,when)
    for i,(a,b) in enumerate(zip(ref["moving_samples"],trial["moving_samples"])):
        x,y=a["motion"],b["motion"]
        t=i*150
        record("action",t,a["cmd"]["action"],b["cmd"]["action"])
        record("request",t,*[tuple(r["cmd"][k] for k in ("vx_m_s","vy_m_s")) for r in (a,b)])
        record("odom",t,x["odom_mm"],y["odom_mm"])
        peak=max(peak,math.dist(x["odom_mm"],y["odom_mm"]))
        for field,name in (("sampled_body","sampled"),("field_targets_mm_s","smoothed")):
            for k,(u,v) in enumerate(zip(x[field],y[field])):
                record(name,t+10*k,u,v)
        if a["exposure"] and b["exposure"]:
            record("images",t+50,a["exposure"]["image_sha256"],b["exposure"]["image_sha256"])
        plans=[r["rows"][i]["policy_execution"] for r in (ref,trial)]
        record("skill",t,*[p["execute"]["active_skill"] if p else None for p in plans])
        record("proposal",t,*[p["selected_skill"] if p else None for p in plans])
    return dict(first_ms=times,max_decision_separation_mm=round(peak,4))


def audit(data):
    check(data["cases"]==list(CASES) and data["team"]=="white" and data["ticks"]==22
          and data["schema"]==1 and set(data["raw"])==set(CASES),"wrong clock protocol")
    result={}
    for case,reports in data["raw"].items():
        check(set(reports)=={"push","twice"} and all(r["team"]=="white" for r in reports.values()),
              "unpaired policies")
        views={k:m.inspect(r,k,.30,22,factory(case)) for k,r in reports.items()}
        delta=m.compare(views["push"],views["twice"],reports["push"],reports["twice"])
        changed=compare_case(reports["push"],reports["twice"])
        branches={}
        for arm,r in reports.items():
            slots=[x for row in r["moving_samples"] for x in row["motion"]["slots"]]
            comp=compare_case(data["raw"]["ready"][arm],r)
            if case=="single":
                check(not comp["first_ms"] and comp["max_decision_separation_mm"]==0.
                      and r["end_reason"]==data["raw"]["ready"][arm]["end_reason"]
                      and len(r["moving_samples"])==len(data["raw"]["ready"][arm]["moving_samples"]),
                      "single loss changed execution")
            branches[arm]=dict(**{k:v for k,v in views[arm].items() if k!="calls"},
                stale_ms=[(s["slot_ns"]-BEGIN)//MS for s in slots if s["status"]=="old_feedback"],
                versus_ready=comp)
        result[case]=dict(branches=branches,between=changed,forced_ms=delta["first_forced_ms"],
                          first_integrated_position_ms=delta["first_integrated_position_change_ms"])
    return dict(conditions=result,actor_sha256=data["actor_sha256"],source="synthetic",sent_frames=0)


def run(root):
    import cv2
    from .moving_view_scene import Scene
    cv2.setNumThreads(1)
    world=Scene()
    raw={}
    for case in CASES:
        raw[case]={arm:m.run_arm(root,world,"white",arm,22,.30,factory(case))
                   for arm in ("push","twice")}
        print("closed",case,flush=True)
    return dict(schema=1,team="white",ticks=22,cases=list(CASES),raw=raw,
                actor_sha256=sha256((root/"ppo_generalist.onnx").read_bytes()).hexdigest())


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--generate",action="store_true")
    mode.add_argument("--summary",type=Path,help="save a new independent recount")
    args=p.parse_args()
    src=args.folder/"clocked.json"
    dest=args.folder/"clocked_audit.json"
    if args.generate:
        from .closed_loop import models
        check(not src.exists() and not dest.exists(),"use an empty destination")
        with models() as root:
            data=run(root)
        report=audit(data)
        args.folder.mkdir(exist_ok=True,parents=True)
        with src.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    raw=src.read_bytes()
    report=dict(input_sha256=sha256(raw).hexdigest(),**audit(json.loads(raw)))
    if args.summary:
        dest=args.summary
    if args.generate or args.summary:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,allow_nan=False,indent=2)
            f.write("\n")
    check(json.loads(dest.read_text(encoding="utf8"))==report,"changed clock summary")
    for k,v in report["conditions"].items():
        print(k,v["between"],v["branches"]["push"]["versus_ready"])
