"""Separate proposed local avoidance, admitted requests and actual travel.

Replay a single alternative pulse only at a gate-approved local detour. Each
alternative brakes thereafter. Pair continue/return by *causally available*
evidence, never use opponent truth or later images to choose a steering cue.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from . import lane_open as lane, lane_pulse as pulse, phase_run as run

check, data = lane.check,pulse.data
OUT = run.ROOT/"steer.json"


def candidate(row,sample):
    """Recover the scout's actual local request without access to truth."""
    m,cmd = sample["motion"],sample["cmd"]
    ex = row["policy_execution"]
    if (not ex or (row["policy_use"] or {}).get("fix") or ex["execute"]["active_skill"]!=8
            or cmd["action"] in ("stop","hold_goal")):
        return None
    route = pulse.p.guard.route
    car,kin = route.inputs(ex,0)
    if kin[0]<0:
        return None
    r = route.locked_route(ex,0,car,kin,request=[cmd["vx_m_s"],cmd["vy_m_s"]])
    if not (r and r["local_detour"] and r["request_matches_local"]):
        return None
    return dict(admitted=m["applied"]==cmd,action=m["guard"]["action"],
                age_ms=round(1000*kin[4]),target=r["target_mm"],side=1 if kin[1]>car[1] else -1)


def evidence(z,now,side):
    # Include only already finished outputs. This is an image-space cue on
    # a moving vehicle; its slope is not ego-motion compensated.
    packets = [p for p in z["packets"] if p.get("side_ready",now+1)<=now]
    window = [(p["ms"],p["event"]["proposal"]) for p in packets[-4:]]
    fit = lane.measure(window,side)
    t = window[-1][0] if window else None
    return dict(t_ms=t,inner_out=bool(fit and fit["inner"]["outward"] and now-t<=lane.STEP),
                side_digest=run.lab.fingerprint(window))


def first_distinct(a,b):
    """Optimistic earliest discriminator on the two original unmodified drives."""
    result = dict(side=None,main=None)
    for x,y in zip(a["packets"],b["packets"]):
        check(x["ms"]==y["ms"] and x["pair"]==y["pair"],"misaligned clock")
        if x["pose"]!=y["pose"]:
            break
        if (result["side"] is None and "event" in x and "event" in y and
                x["event"]["proposal"]!=y["event"]["proposal"]):
            result["side"] = max(x["side_ready"],y["side_ready"])
        if (result["main"] is None and x["pair"] and "front_rows" in x and "front_rows" in y
                and x["front_rows"]!=y["front_rows"]):
            result["main"] = max(x["ready"],y["ready"])
    return result


def trail(z,info,now):
    """Use the measured cutoff even if the log has a partial final command."""
    index = now//lane.STEP
    bot = pulse.prefix(info,z["samples"][:index+1])
    steps = min(lane.STEP,z["end_ms"]-now)//5
    check(steps>=0,"beyond cutoff")
    origin = bot.history[now//5]
    end = bot.history[now//5+steps]
    return dict(ms=5*steps,xy_mm=[round(b-a,4) for a,b in zip(origin,end,strict=True)])


def study():
    path = run.ROOT/"score.json"
    score = json.loads(path.read_bytes())
    check(score["protocol"]==data.digest(run.ROOT/"matches"/"protocol.json")
          and len(score["table"])==424,"invalid parent")
    records,experiments,paired = {},{},{}
    for group,k,clock,mode in run.design():
        name = run.title(k,clock,mode)
        filepath = run.ROOT/"matches"/(name+".json.gz")
        check(score["files"][name]==data.digest(filepath),"archive mismatch")
        z = run.runs.unpack(filepath)
        expected = score["table"][name]["history"]
        info = dict(group=group,seed=k[0],dx=k[1],arm=k[2],grip=k[4],mode=mode,clock=clock)
        seen = set()
        for i,s in enumerate(z["samples"]):
            row = z["trace"]["rows"][i]
            req = candidate(row,s)
            if req is None:
                continue
            now = i*lane.STEP
            seen.add(str(now))
            audit = expected[str(now)]
            check(all(req[key]==audit[key] for key in ("age_ms","admitted")),"detour mismatch")
            key = name+"@"+str(now)
            item = records[key] = dict(**info,now=now,**req,historical=audit["historical"])
            if not req["admitted"]:
                continue
            cue = evidence(z,now,req["side"])
            check(cue["t_ms"] is not None and req["target"]==lane.TARGET,"no scout evidence")
            item.update(**cue,travel=trail(z,info,now))
            # Main policy input and native request agree. A faster side
            # channel may already have seen the first post-turn image.
            token = f"{k[0]}_{k[1]}_{clock}_{mode}_{now}"
            if k[2]=="continue":
                paired[token] = (z,key)
            else:
                old,prior = paired.pop(token)
                check(old["samples"][:i+1]==z["samples"][:i+1] and
                      run.lab.fingerprint(old["trace"]["rows"][:i+1])==
                      run.lab.fingerprint(z["trace"]["rows"][:i+1]),"different main evidence "+token)
                records[prior]["same_window"] = item["same_window"] = records[prior]["side_digest"]==cue["side_digest"]
                records[prior]["earliest_difference_ms"] = item["earliest_difference_ms"] = first_distinct(old,z)
            # Choice set does not depend on the historical label. The judge uses
            # 5 degrees for the folded path, just as the camera fixture does.
            trial = pulse.experiment(info,z,dict(now=now,target=req["target"],t_ms=cue["t_ms"]))
            experiments[key] = trial
            if k[2]=="return":
                for arm in pulse.ARMS:
                    check(trial["arms"][arm]["free_motion"]==experiments[prior]["arms"][arm]["free_motion"],
                          "twin counterfactual changed")
        check(seen==set(expected),"unmatched recorded detour")
    check(not paired,"missing twin")
    summary = {}
    for truth in (False,True):
        for arm in pulse.c.ARMS:
            all_keys = [k for k,r in records.items() if r["arm"]==arm and r["historical"]==truth]
            keys = [k for k in all_keys if k in experiments]
            subset = [experiments[k] for k in keys]
            stats = pulse.summarize(subset)
            stats.update(actions=dict(Counter(records[k]["action"] for k in all_keys)),
                         inner=sum(records[k]["inner_out"] for k in keys),
                         admitted_ms=dict(Counter(str(records[k]["now"]) for k in keys)),
                         held=sum(records[k]["group"]=="held" for k in keys))
            summary[("past_" if truth else "current_")+arm] = stats
    return dict(parent=data.digest(path),sent_frames=0,summary=summary,rows=records,experiments=experiments)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--out",type=Path,default=OUT)
    args = cli.parse_args()
    result = study()
    for key,r in result["summary"].items():
        print(key,r["actions"],r["admitted_ms"],r["inner"],r["held"],
              [(m,v["stress"]["observed"]["contact"],v["stress"]["observed"]["pad"],
                v["metrics"]["closer_mm"]) for m,v in r["arms"].items()])
    data.verify(result,args.out,args.save)
