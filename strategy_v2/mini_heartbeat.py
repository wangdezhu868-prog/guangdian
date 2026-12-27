"""Offline gate -> complete UART frame -> 100 Hz GMR targets. No serial I/O."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hardware_v3.electronics import gmr
from hardware_v3.electronics.chassis_link import ZERO
from hardware_v3.electronics.delivery import MS,STEP
from hardware_v3.stop.log import check,stamp
from rival_vision import reaction


SOURCE=Path(__file__).resolve().parents[1]/"rival_vision/results/consumption/playback.json"
TICK=10*MS
UART=((len(ZERO)*10*1_000_000+115199)//115200)*1000
RADIUS=np.float32(.093)+np.float32(.085)


def wheels(targets):
    """D/GMR Drive_Motor A-D wheel targets, before PI. Last axis = forward, left, CCW."""
    a=np.asarray(targets,dtype=np.float32)
    check(a.ndim>=1 and a.shape[-1]==3 and np.isfinite(a).all(),"invalid body targets")
    x,y,z=np.moveaxis(a,-1,0)
    p,q,r=y+x,-y+x,z*RADIUS
    return np.clip(np.stack((p-r,q-r,p+r,q+r),axis=-1),-3.5,3.5)


def schedule(trace,start_ns,end_ns,phase_ns=0):
    """Rows = (sample ns, first affected 5 ms step, latest slot, first slot of its origin).

    Slot -1 means initial rest. The first-slot column is diagnostic only.
    Preserve the packet timing even for the one-value-per-decision comparison.
    """
    start,end,phase=map(stamp,(start_ns,end_ns,phase_ns))
    check(0<end-start<=120_000*MS and phase<TICK and len(trace)>0,"invalid horizon")
    times,first=[],[]
    origin=previous=-1
    free=start
    for j,s in enumerate(trace):
        t=stamp(s["slot_ns"])
        curr=-1 if s["origin"] is None else stamp(s["origin"])
        check(start<=t<end and t>previous and origin<=curr and
              (curr==-1 or start<=curr<=t),"gate order or origin")
        v=s["body_mm_s_mrad_s"]
        check(len(v)==3 and all(type(x) is int for x in v) and abs(v[2])<=250
              and 1000*(abs(v[0])+abs(v[1]))+178*abs(v[2])<=650000,"bad wire budget")
        check((s["status"]=="ok" and curr>=0 and t-curr<220*MS) or not any(v),
              "nonzero inhibited or stale request")
        free=max(free,t)+UART
        times.append(free-start)
        first.append(j if j==0 or curr!=origin else first[-1])
        origin,previous=curr,t
    ticks=np.arange(phase,end-start,TICK,dtype=np.int64)
    # If more than one packet arrived, use only the newest complete frame.
    slot=np.searchsorted(times,ticks,side="right")-1
    head=np.asarray([*first,-1],dtype=np.int64)[slot]
    return np.column_stack((ticks+start,(ticks+STEP-1)//STEP,slot,head))


def targets(trace,table,*,first_only=False):
    """Return sampled signed wire vectors and smoothed float32 body targets at 100 Hz."""
    ids=table[:,3 if first_only else 2]
    vectors=np.asarray([s["body_mm_s_mrad_s"] for s in trace]+[[0,0,0]],dtype=np.int32)
    check(np.all((ids>=-1)&(ids<len(trace))),"invalid slot")
    requests=vectors[ids]
    return requests,gmr.replay(requests)


def physics(table,body,steps):
    """Return held body targets for the first 'steps' physics substeps, end exclusive."""
    check(type(steps) is int and 0<=steps<=24000 and body.shape==(len(table),3)
          and np.isfinite(body).all(),"invalid integration history")
    updates=table[:,1]
    check(np.all(updates>=0) and np.all(np.diff(updates)>0),"unordered samples")
    source=np.searchsorted(updates,np.arange(steps),side="right")-1
    return np.vstack((body,np.zeros((1,3),dtype=body.dtype)))[source]


def comparison(trace,start,end,phase):
    table=schedule(trace,start,end,phase)
    raw,body=targets(trace,table)
    held,baseline=targets(trace,table,first_only=True)
    slots=table[:,2]
    blocked=np.asarray([s["status"]!="ok" for s in trace]+[False])[slots]
    missed=blocked & np.any(held!=0,axis=1)
    changed=np.any(raw!=held,axis=1)
    delta=np.abs(wheels(body)-wheels(baseline))
    # Only count 5 ms intervals that are wholly inside the recorded horizon.
    n=(end-start)//STEP
    diff=np.any(physics(table,body,n)!=physics(table,baseline,n),axis=1)
    example=None
    if missed.any():
        i=int(np.flatnonzero(missed)[0])
        t,k,j,h=map(int,table[i])
        s=trace[j]
        example=dict(origin=s["origin"],held_slot_ns=trace[h]["slot_ns"],
            zero_slot_ns=s["slot_ns"],reason=s["status"],sample_ns=t,physics_step=k,
            first_only_mm_s_mrad_s=held[i].tolist(),actual_preview_mm_s_mrad_s=raw[i].tolist(),
            first_only_target=baseline[i].tolist(),full_target=body[i].tolist())
    return dict(phase_ns=phase,samples=len(table),changed_request_ticks=int(changed.sum()),
                missed_zero_ticks=int(missed.sum()),
                missed_zero_origins=len({trace[j]["origin"] for j in slots[missed]}),
                different_target_ticks=int(np.any(body!=baseline,axis=1).sum()),
                max_wheel_difference_mm_s=round(float(delta.max(initial=0))*1000,4),
                physics_steps=n,different_physics_steps=int(diff.sum()),first_missed_zero=example)


def inspect_run(report):
    check(report.get("offline_only") is True and report["sent_frames"]==0 and
          report.get("policy_trace_version")==1 and report["source"] in ("synthetic","pi"),
          "need no-transmit offline playback")
    start,end,rows=reaction.playback(report)
    gates={}
    for name in reaction.GATES:
        reaction.gate_index(report,name,start,end,rows)
        trace=report[name]["trace"]
        first={}
        changed=Counter()
        for s in trace:
            u=s["body_mm_s_mrad_s"]
            if first.setdefault(s["origin"],u)!=u:
                changed[s["status"]]+=1
        gates[name]=dict(slots=len(trace),later_changed_slots=dict(changed),
                         phases=[comparison(trace,start,end,p*MS) for p in range(10)])
    return dict(source=report["source"],team=report["team"],golden=report["golden"],
                session_sha256=report["session_sha256"],start_ns=start,end_ns=end,gates=gates)


def audit(source=SOURCE):
    raw=source.read_bytes()
    obj=json.loads(raw)
    runs=obj if isinstance(obj,list) else [obj]
    check(bool(runs),"missing playback")
    return dict(schema=1,scope="offline_gate_targets_only",transmitted=0,
                input_sha256=sha256(raw).hexdigest(),uart_ns=UART,mcu_ns=TICK,physics_ns=STEP,
                runs=[inspect_run(r) for r in runs])


def cadence(source=SOURCE):
    """Hold recorded decisions and their initial gates fixed. Vary only periodic feedback."""
    from rival_vision.closed_loop import heartbeat_audit,records

    raw=source.read_bytes()
    digest=sha256(raw).hexdigest()
    check(digest=="c9a71241bec652bd4786c540a744e20d719a5600fb94e6438d692e6d1e412c61",
          "cadence comparison requires original synthetic playback")
    scenarios={"fixture":(150,[2100]),"slow":(150,[]),"nominal":(50,[]),
               "drop_one":(50,[350]),"drop_two":(50,[350,400])}
    result=[]
    for report in json.loads(raw):
        start,end,rows=reaction.playback(report)
        check(report["source"]=="synthetic" and report["sent_frames"]==0 and
              end-start==2700*MS,"wrong synthetic playback")
        def series(name,value,period,skip):
            return records([dict(sample_ns=start+i*MS,ready_ns=start+i*MS,**{name:value})
                            for i in range(0,2701,period) if i not in skip],name)
        # closed_loop.synthetic uses constant heading and this valid disabled=False frame.
        poses=series("pose",[450.,1000.,0.],50,[])
        feedback=(bytes([123])+bytes(21)+bytes([123,125])).hex()
        tests={}
        for key,(period,skip) in scenarios.items():
            samples=series("feedback_hex",feedback,period,skip)
            by_gate={}
            for name in reaction.GATES:
                g=heartbeat_audit(rows,poses,samples,0.,start,end,on_ready=name=="heartbeat_ready")
                if key=="fixture":
                    check(g==report[name],"original synthetic gate not reproduced")
                reaction.gate_index({name:g},name,start,end,rows)
                phases=[comparison(g["trace"],start,end,p*MS) for p in range(10)]
                bounds={}
                for field in ("missed_zero_origins","missed_zero_ticks","different_target_ticks",
                              "max_wheel_difference_mm_s","different_physics_steps"):
                    values=[z[field] for z in phases]
                    bounds[field]=[min(values),max(values)]
                by_gate[name]=dict(status=g["gates"],phase_ranges=bounds,
                                   example_phase0=phases[0]["first_missed_zero"])
            tests[key]=dict(period_ms=period,omitted_ms=skip,gates=by_gate)
        result.append(dict(golden=report["golden"],tests=tests))
    return dict(schema=1,scope="synthetic_feedback_only_fixed_decision_previews",
                transmitted=0,input_sha256=digest,pose_ms=50,phase_ms=list(range(10)),runs=result)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=SOURCE)
    p.add_argument("--cadence",action="store_true",help="synthetic feedback sensitivity only")
    p.add_argument("--save",type=Path)
    args=p.parse_args()
    report=cadence(args.input) if args.cadence else audit(args.input)
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,allow_nan=False,indent=2)
            f.write("\n")
    for run in report["runs"]:
        if args.cadence:
            for key,record in run["tests"].items():
                print("gold" if run["golden"] else "regular",key,
                      {name:g["phase_ranges"]["missed_zero_origins"]
                       for name,g in record["gates"].items()})
            continue
        for name,g in run["gates"].items():
            print(run["team"],"gold" if run["golden"] else "regular",name,
                  g["later_changed_slots"])
            for key in ("missed_zero_origins","missed_zero_ticks","different_target_ticks",
                        "max_wheel_difference_mm_s","different_physics_steps"):
                values=[s[key] for s in g["phases"]]
                print(" ",key,min(values),max(values))


if __name__=="__main__":
    main()
