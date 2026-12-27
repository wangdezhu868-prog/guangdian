"""One-step re-evaluation, never a command source. Freeze the actor, features and route state."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from hardware_v3.stop.log import check
from strategy_v2.mini_push import PushSkillLibraryCPU
from . import push_consensus as pc, push_follow as pf, push_memory as pm, contact_view as cv
from .contact_view_scene import PROBES,CHECK
from .plan_trace import candidate
from .route_evidence import inputs, locked_route


def correct(tracks, positions):
    """Change XY only, gated on existing reliable same-team, same-value slots."""
    out = tracks.copy()
    keep = np.flatnonzero((out[:,4]>=0)&(out[:,5]>=.14))
    if not len(keep) or not positions:
        return out, 0
    xy = pm.points(positions)
    cost = np.linalg.norm(out[keep,:2][:,None,:]-xy[None,:,:],axis=-1)
    for j,p in enumerate(positions):
        v = pf.signed(p["team"]+"_"+p["kind"])
        good = np.zeros(len(keep),bool) if v is None else (
            (out[keep,2]==int(v<0))&(out[keep,3]==abs(v)))
        cost[~good,j] = np.inf
    r,c = linear_sum_assignment(np.column_stack((cost,np.full((len(keep),len(keep)),pf.DIAMETER))))
    paired = c < len(xy)
    out[keep[r[paired]],:2] = xy[c[paired]]
    return out,int(paired.sum())


def search(plan, tracks, kin):
    bot = PushSkillLibraryCPU(0)
    bot.evaluate(plan["car_v2"],tracks,np.array(plan["summary"],np.float32),kin,plan["now_s"],golden=True)
    return candidate(bot)


def path(plan):
    return None if plan is None else plan["route_mm"]


def count_xy(tracks, state):
    items = [dict(x=x,y=y,team="unknown",kind="unknown")
             for x,y,_,_,age,cf,*_ in tracks if age>=0 and cf>=.14]
    return len(items)-cv.centers(items,state)[1]


def audit(raw, frozen):
    check(sha256(raw).hexdigest()==frozen["input_sha256"],"replay changed")
    data = json.loads(raw)
    rec = data["record"]
    stream = pm.inputs(data["packets"],rec["moving_samples"],[r["tick_ns"] for r in rec["rows"][:-1]])
    forecasts = list(pc.play(stream))
    rows = []
    for i,(frame,row) in enumerate(zip(forecasts,rec["rows"][1:-1],strict=True)):
        ex = row["policy_execution"]
        car,kin = inputs(ex,0)
        plan = ex["plan"]
        slots = np.asarray(plan["tracks"],np.float32)
        before = search(plan,slots,plan["opp_kin"])
        check(before==plan["best"], "stock candidate changed")
        changed,n = correct(slots,frame["positions"]["consensus"])
        after = search(plan,changed,plan["opp_kin"])
        # Evaluation only. The true opponent position never enters the above searches.
        target = data["reference"]["snapshots"][2*i+1]
        check(target["ms"]==frame["ms"],"clock mismatch")
        held = row["policy_use"]["fix"] is None and kin[0]>=0 and kin[4]<1.8
        detour = locked_route(ex,0,car,kin,ref_xy=target["rival_mm"])
        alternate = plan["opp_kin"].copy()
        if held:
            alternate[:2] = target["rival_mm"]
        other = search(plan,slots,alternate) if held else before
        rows.append(dict(ms=frame["ms"],after_contact=data["packets"][i]["ms"]>frozen["contact_ms"],
                    paired=n, old_hits=count_xy(slots,target), adjusted_hits=count_xy(changed,target),
                    has_old=before is not None, has_adjusted=after is not None,
                    best_path_changed=path(before)!=path(after), held=held,
                    has_route=detour is not None, detour=bool(detour and detour["local_detour"]),
                    true_xy_detour=bool(detour and detour["reference"]["would_detour"]),
                    held_xy_changes_blitz=path(before)!=path(other)))
    return rows


def report():
    rows = {}
    root = pc.ROOT
    frozen = json.loads((root/"check"/"audit.json").read_bytes())
    for name in (*pf.CASES,*PROBES,*CHECK):
        src = pf.CASES.get(name,root/("probes" if name in PROBES else "check")/(name+".json"))
        rows[name] = audit(src.read_bytes(),frozen["cases"][name])
    def tally(group):
        z = Counter()
        for r in group:
            z.update({k:int(v) for k,v in r.items() if k!="ms"})
            z["frames"] += 1
            z["held_route"] += int(r["held"] and r["has_route"])
            z["held_actual_avoid"] += int(r["held"] and r["detour"])
            z["held_detour_diff"] += int(r["held"] and r["detour"]!=r["true_xy_detour"])
            z["appeared"] += int(r["has_adjusted"] and not r["has_old"])
            z["vanished"] += int(r["has_old"] and not r["has_adjusted"])
        return dict(z)
    return dict(source="synthetic",sent_frames=0,rows=rows,all=tally(r for group in rows.values() for r in group),
                check=tally(r for name in CHECK for r in rows[name] if r["after_contact"]))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    dest = pc.ROOT/"routes.json"
    data = report()
    if args.save:
        cv.write(dest,data)
    check(data==json.loads(dest.read_bytes()), "route audit changed")
    print(data["all"],data["check"])
