"""Identical observations can require opposite lead decisions at the same gate.

This is a diagnostic of observability, not a benchmark of a learned policy.
"""
from pathlib import Path
import argparse
import numpy as np
from hardware_v3.rival.tracker import PoseBuffer
from hardware_v3.field.session import write
from .guard import challenge
from .observer import GateObserver
from .geometry import LENSES,margin
from .stress import true_pose,target,observe


def run():
    hidden=[]
    trials=[]
    for seed in range(42800,42824):
        white=bool(seed%2)
        team="white" if white else "red"
        rng=np.random.default_rng(seed)
        pose=PoseBuffer()
        bias=rng.normal(size=3)*[5.,5.,.4]
        obs=GateObserver(team,LENSES,generation=1)
        for i in range(83):
            t=i*.05
            if i==0: pose.push(0.,np.asarray(true_pose(0.,white,False))+bias)
            for delta in (.025,.050):
                pose.push(t+delta,np.asarray(true_pose(t+delta,white,False))+bias)
            packet=observe(t,"clear",white,pose,rng)
            now=t+.052
            data=obs.ingest(packet,pose,now)
            # Two unobserved opposing goals, with zero points or one scoring king.
            # Neither hidden variable nor score enters the observer.
            if i==40:
                assert margin(target(t,"clear",white),team)>0
                for poly in packet[1]["visible_regions_mm"]:
                    x=np.array(poly)[:,0]
                    assert (x.min()>400.) if white else (x.max()<2600.)
                assert data["lead"] is None
                hidden.append(dict(seed=seed,local_rook_seen=data["observed_points"][team]==5,
                        true_differences=[5,-5],reported_lead=data["lead"]))
            if i in (56,60,66):
                # The callback is run after 46 ms on a synthetic 20 Hz stream.
                # Model probabilities are deliberately fixed and are NOT network output.
                event=challenge(data,now,.72,.18)
                trials.append(dict(seed=seed,frame=i,t=t+.006,
                    own_present=bool(margin(target(t+.006,"clear",white),team)>0),
                    flag=event["status"]=="positive_forecast_after_observed_departure"))
    summary={}
    for i in (56,60,66):
        rows=[r for r in trials if r["frame"]==i]
        summary[str(i)]=dict(exposure_s=round(rows[0]["t"],4),trials=len(rows),
              own_rook_inside=sum(r["own_present"] for r in rows),warnings=sum(r["flag"] for r in rows))
    return dict(source="synthetic",start_seed=42800,hidden_opponent_pairs=len(hidden),
           indistinguishable_truth_differences=[5,-5],verified_leads=0,
           pairs_with_visible_own_rook=sum(r["local_rook_seen"] for r in hidden),
           forecast_input="Fixed example only. p(lead)=0.72, p(behind)=0.18.",
           stale_lead_alerts=summary,warning="No complete score, no model-performance claim.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    stats=run()
    write(cli.parse_args().out,stats)
    print(stats)
