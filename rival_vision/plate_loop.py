"""Closed-loop plate memory experiment: the next exposure follows the branch's own command."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from hardware_v3.stop.log import check
from strategy_v2.mind_camera import MultiBelief
from . import contact_view as cv, plate_fusion as f, push_quality as pq
from .contact_view_scene import CHECK, ContactMotion, sim
from .moving_clock import compare_case

TICKS=27
STOCK=Path(__file__).resolve().parent/"results/push_trials/check"


class Finish(ContactMotion):
    """Reconstruct entry on a separate evaluation-only world, including the final 150 ms."""
    def __init__(self, reference):
        self.labels = reference["labels"]
        self.first = self.other = None
        super().__init__(.30,pieces=reference["initial_mm"])

    def substep(self,target,ms):
        super().substep(target,ms)
        points = self.data.qpos[4:].reshape(32,3)
        for label,(x,y,_) in zip(self.labels,points):
            if sim.inside(x,y):
                if label.startswith("red_") and self.first is None:
                    self.first = ms+5
                if label.startswith("white_") and self.other is None:
                    self.other = ms+5


def generate(root,layout,arm):
    fusion=f.Fusion(arm)
    data=cv.generate(root,TICKS,layout,fusion=fusion)
    data["fusion"]=dict(arm=arm,events=fusion.events)
    return data


def compare_prefix(d, old):
    # The shorter run has no exposure after its last control request.
    r,s=d["record"],old["record"]
    n=old["ticks"]-1
    for k in ("weights","mujoco","layout","mu"):
        check(d[k]==old[k],"changed baseline "+k)
    check(d["packets"][:n]==old["packets"] and d["frames"][:2*n]==old["frames"],"old pixels changed")
    check(r["rows"][:n+1]==s["rows"][:-1] and r["moving_samples"][:n]==s["moving_samples"][:-1]
          and r["commit_heads"][:n]==s["commit_heads"],"old actions changed")
    def movement(record):
        return {k:v for k,v in record["moving_samples"][n].items() if k!="exposure"}
    check(movement(r)==movement(s),"old terminal movement changed")


def replay(data,pixels=False):
    check(data["ticks"]==TICKS and data["layout"] in CHECK,"unexpected length or layout")
    base=cv.audit(data,verify_pixels=pixels)
    rec=data["record"]
    ref=data["reference"]
    arm=data["fusion"]["arm"]
    control=f.Fusion(arm)
    native=MultiBelief(0)
    scorer=Finish(ref)
    times=[]
    score_rows=[]
    last=None
    for i,sample in enumerate(rec["moving_samples"]):
        scorer.advance(sample["cmd"],i)
        if i==0:
            continue
        row=rec["rows"][i]
        plan=row["policy_execution"]["plan"]
        packet=data["packets"][i-1]
        t=packet["ms"]
        now=plan["now_s"]
        check(round(now*1000)==t+100,"bad exposure")
        dt=.15 if last is None else now-last
        last=now
        xy=rec["moving_samples"][i-1]["exposure"]["odom_mm"]
        car=np.asarray(plan["car_v2"],np.float32)
        control.observe(packet,xy)
        control.now=t+100
        measurements=[(h["x"],h["y"],f.TEAM[h["team"]],f.pf.VALUES.get(h["kind"],0),now-t/1000)
                      for h in packet["pieces"]]
        native.regions=packet["regions"]
        plain=native.update(car, measurements, True, dt_control=dt)
        tracks,summary=control.adapt(car,plain,dt)
        check(np.array_equal(tracks,np.asarray(plan["tracks"])) and
              np.array_equal(summary,np.asarray(plan["summary"])), "different policy inputs")
        if t>base["first_plate_ms"]:
            times.append(t+100)
            score_rows.append(pq.judge(pq.original(row),ref["snapshots"][2*i-1],ref["labels"]))
    check(control.events==data["fusion"]["events"] and scorer.history==ref["snapshots"]
          and score_rows, "estimation or scoring trace changed")
    return dict(first_contact_ms=base["first_plate_ms"],first_red_ms=scorer.first,first_white_ms=scorer.other,
                fresh=base["new_fixes"], fallback_ms=next((e["ms"] for e in control.events if e["fallback"]),None),
                red_at_end=sum(sim.inside(x*.001,y*.001) and name.startswith("red_")
                    for (x,y),name in zip(scorer.history[-1]["xy_mm"],scorer.labels,strict=True)),
                times=times,measurements=score_rows)


def compare(stock,trial):
    a,b=stock["record"],trial["record"]
    delta=compare_case(a,b)
    first=delta["first_ms"]
    for i,(l,r) in enumerate(zip(a["rows"][1:-1],b["rows"][1:-1],strict=True)):
        u,v=l["policy_execution"],r["policy_execution"]
        for name,x,y in (("tracks",u["plan"]["tracks"],v["plan"]["tracks"]),
                         ("summary",u["plan"]["summary"],v["plan"]["summary"]),
                         ("best",u["plan"]["best"],v["plan"]["best"]),
                         ("commitment",u["plan"]["after"],v["plan"]["after"]),
                         ("head",a["commit_heads"][i],b["commit_heads"][i])):
            if x!=y:
                first.setdefault(name,150*(i+1))
    check("request" not in first or first.get("tracks",9999)<=first["request"],"change before intervention")
    check("sampled" not in first or first.get("request",9999)<first["sampled"],"earlier MCU change")
    check("images" not in first or first.get("smoothed",9999)<first["images"],"image diverged early")
    for i,(x,y) in enumerate(zip(stock["packets"],trial["packets"],strict=True)):
        if x["ms"]<first.get("images",9999):
            check(x==y and stock["frames"][2*i:2*i+2]==trial["frames"][2*i:2*i+2],"unpaired packets")
    return delta


def score(arms):
    common=set.intersection(*(set(z["times"]) for z in arms.values()))
    goal=min((z["first_red_ms"] for z in arms.values() if z["first_red_ms"] is not None),
             default=TICKS*150+1)
    common=sorted(t for t in common if t<goal)
    check(common,"no common pre-goal decision")
    for branch in arms.values():
        times=branch.pop("times")
        stats=branch.pop("measurements")
        branch["common"]=dict.fromkeys(stats[0],0)
        for t,values in zip(times,stats,strict=True):
            if t in common:
                for k,v in values.items():
                    branch["common"][k]+=v
    return dict(common_ms=common,arms=arms)


def run(dest,generate_all=False,check_pixels=False,resume=False):
    results={}
    check(not resume or generate_all,"resume is for generation")
    if generate_all:
        check(dest.exists()==resume and not (dest/"summary.json").exists(),"expected a fresh run")
    with cv.closed_loop.models() if generate_all else nullcontext() as root:
        for case in CHECK:
            records={}
            facts={}
            for arm in f.ARMS:
                path=dest/(case+"_"+arm+".json")
                if generate_all and not path.exists():
                    d=generate(root,case,arm)
                    replay(d)
                    cv.write(path,d,compact=True)
                raw=path.read_bytes()
                data=records[arm]=json.loads(raw)
                check(data["layout"]==case and data["fusion"]["arm"]==arm,"branch mismatch")
                fact=facts[arm]=replay(data,check_pixels or generate_all)
                fact["input_sha256"]=sha256(raw).hexdigest()
                if arm=="stock":
                    compare_prefix(data,json.loads((STOCK/(case+".json")).read_bytes()))
                else:
                    check(data["weights"]==records["stock"]["weights"],"model changed")
                    fact["vs_stock"]=compare(records["stock"],data)
                print(case,arm,fact["first_red_ms"],fact["first_white_ms"],
                      fact.get("vs_stock",{}).get("first_ms",{}),flush=True)
            results[case]=score(facts)
    report=dict(source="synthetic",sent_frames=0,ticks=TICKS,results=results)
    final=dest/"summary.json"
    if generate_all:
        cv.write(final,report)
    check(report==json.loads(final.read_bytes()),"different plate replay")
    return report


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--generate",action="store_true")
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--verify-pixels",action="store_true")
    args=cli.parse_args()
    run(args.dest,args.generate,args.verify_pixels,args.resume)
