"""Independent early-goal test with mirrored camera conditions and complete 60s timeouts."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
import warp as wp
import numpy as np

from strategy_v2.g3_train import OUT,digest
from strategy_v2.g3_race import lane,WIDTH
from strategy_v2.g3_report import report
from strategy_v2.paired_review import MODELS,ROOT,MatchRunner,save
from strategy_v2.strategy_trials import RIVALS
from strategy_v2.arena_v2 import DomainRandomizationConfig

ARMS=("ppo","u2","lane")
SENSORS=("camera","tracker")
RIVALS_=("ppo","br3","raid","buzzer")
SEEDS=(15500000,15510000)


def trial(runner,layouts,tag):
    mid=OUT/"train"/"policy_best.pt"
    seeds,pairs,sensors=[],[],[]
    for name in ARMS:
        us="nn:"+str(mid if name=="u2" else MODELS["ppo"])
        for sensor in SENSORS:
            for o in RIVALS_:
                for j in range(layouts):
                    for direction in (1,-1):
                        seeds.append(SEEDS[int(tag=="dr")]+j)
                        pairs.append((us,RIVALS[o])[::direction])
                        sensors.append((False,sensor=="tracker")[::direction])
    b=runner.skills
    execute=b.execute
    n=len(seeds)
    length=n//len(ARMS)
    ix=torch.arange(n-length,n,device=runner.device)
    s=ix%2
    slot=(ix,s)
    state=torch.zeros((length,WIDTH),device=runner.device)
    logs=torch.zeros((55,length),device=runner.device,dtype=torch.int32)
    torch.cuda.synchronize()

    def act(cars,kin,ticks,active,mask,chosen,switch,cmd):
        i=runner.arena._controls
        if i<55:
            valid=wp.to_torch(active)[ix].bool()
            on,release,x,y=lane(torch,.15*i,wp.to_torch(cars)[slot],wp.to_torch(kin)[slot],
                                wp.to_torch(runner.belief.tracks)[slot],s,state)
            on &= valid
            release &= valid
            logs[i]=torch.where(on,state[:,0].int(),0)
            def set_if(a,branch,test,value):
                arr=wp.to_torch(a)
                dest=arr[branch]
                arr[branch]=torch.where(test.view(-1,*([1]*(dest.ndim-1))),value,dest).to(dest.dtype)
            set_if(b.exec_skill,slot,release,-1)
            set_if(b.exec_phase,slot,release,6)
            set_if(b.exec_meta,slot,release,0.)
            set_if(b.best_aff,(*slot,10,0),on,1.)
            set_if(b.best_aff,(*slot,10,4),on,1.5)
            set_if(b.best_route,(*slot,10),on,torch.stack((x,y),1).repeat(1,6))
            set_if(b.best_pphase,(*slot,10),on,torch.where(state[:,0]==3,3,5))
            set_if(chosen,slot,on,10)
            set_if(switch,slot,on,1)
        return execute(cars,kin,ticks,active,mask,chosen,switch,cmd)
    b.execute=act
    try:
        d=runner._run_period(seeds,pairs,golden=True,lidar_opponent=sensors,
                             dr_config=DomainRandomizationConfig() if tag=="dr" else None,
                             dr_seed=15513284)
    finally:
        b.execute=execute
    if not np.array_equal(runner.arena._lidar_mask.numpy().astype(bool),sensors):
        raise ValueError("Tracker mismatch")
    raw={k:d[k].tolist() for k in ("winner","gold_time","valid","health")}
    raw.update(risk=d["foul_counts"][np.arange(n),np.arange(n)%2].tolist(),
               lane_max_phase=logs.amax(0).tolist(),candidate_trackers=0)
    return raw


def main(layouts,out):
    mid=OUT/"train"/"policy_best.pt"
    info=torch.load(mid,weights_only=True,map_location="cpu")["metadata"]
    if info["update"]!=2:
        raise ValueError("Unexpected intermediate checkpoint, use the archived update 2")
    out.mkdir(parents=True,exist_ok=True)
    n=len(ARMS)*len(SENSORS)*len(RIVALS_)*layouts*2
    paths=[Path(__file__),ROOT/"g3_race.py",ROOT/"g3_report.py",ROOT/"skills.py",ROOT/"arena_v2.py",
           ROOT/"match_runner.py",ROOT/"strategy_trials.py",ROOT/"policy_net.py",ROOT/"obs_builder.py",
           ROOT/"belief.py",ROOT/"opponent_model.py",ROOT/"hysteresis_switcher.py",ROOT.parent/"win_lab"/"warp_match.py",
           ROOT.parent/"win_lab"/"device_arena.py",mid,MODELS["ppo"],MODELS["br3"]]
    setup=dict(arms=ARMS,sensors=SENSORS,opponents=RIVALS_,seeds=SEEDS,layouts=layouts,
               order="arm, opponent sensor, opponent, layout, candidate red then white",
               mode="gold first event, camera only candidate, paired lane-vs-ppo both cameras primary",
               device=torch.cuda.get_device_name(),dr_seed=15513284,sha256={str(p):digest(p) for p in paths})
    manifest=out/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8"))!=json.loads(json.dumps(setup)):
        raise ValueError("Protocol mismatch")
    save(manifest,setup)
    runner=None
    for tag in ("standard","dr"):
        dest=out/(tag+".json")
        if dest.exists():
            continue
        t0=monotonic()
        print("Start",tag,n,flush=True)
        if runner is None:
            runner=MatchRunner(n,shared_localization=True)
        raw=trial(runner,layouts,tag)
        raw["seconds"]=round(monotonic()-t0,1)
        save(dest,raw)
        print("Finished",tag,sum(raw["valid"]),raw["seconds"],flush=True)
    report(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--layouts",type=int,default=12)
    parser.add_argument("--out",type=Path,default=OUT/"race")
    main(**vars(parser.parse_args()))
