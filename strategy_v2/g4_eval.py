"""Fourth gold race. Locked paired GPU development and confirmation epochs."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
import warp as wp
import numpy as np

from strategy_v2.g3_train import digest
from strategy_v2.g4_lane import NAMES,WIDTH,step
from strategy_v2.paired_review import MODELS,ROOT,MatchRunner,save
from strategy_v2.strategy_trials import RIVALS
from strategy_v2.arena_v2 import DomainRandomizationConfig

OUT=ROOT/"results"/"g4"
RIVALS_=("ppo","br2","br3","raid","buzzer")
STAGES={"dev":(17400000,12),"confirm":(17500000,48),"extra":(17600000,48)}
CRITERION="Select among names after lane by max pooled pure wins, then fewer risky games, then list order. Confirm vs PPO primary; G3 secondary."


def trial(runner,layouts,tag,seed,drseed,arms):
    seeds,pairs,sensors=[],[],[]
    us="nn:"+str(MODELS["ppo"])
    for name in arms:
        for o in RIVALS_:
            for j in range(layouts):
                for direction in (1,-1):
                    seeds.append(seed+j)
                    pairs.append((us,RIVALS[o])[::direction])
                    sensors.append((False,False))
    b=runner.skills
    execute=b.execute
    n=len(seeds)
    length=n-n//len(arms)
    codes=torch.tensor([NAMES.index(a) for a in arms[1:]],device=runner.device).repeat_interleave(n//len(arms))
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
            on,release,x,y=step(torch,.15*i,wp.to_torch(cars)[slot],wp.to_torch(kin)[slot],
                                wp.to_torch(runner.belief.tracks)[slot],s,state,codes)
            on &= valid
            release &= valid
            logs[i]=torch.where(on,state[:,0].int(),torch.where(release,-1-state[:,9].int(),0))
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
                             dr_seed=drseed)
    finally:
        b.execute=execute
    if not np.array_equal(runner.arena._lidar_mask.numpy().astype(bool),sensors):
        raise ValueError("Tracker mismatch")

    raw={k:d[k].tolist() for k in ("winner","gold_time","valid","health","score")}
    trace=logs.cpu().numpy()
    raw.update(risk=d["foul_counts"][np.arange(n),np.arange(n)%2].tolist(),
               max_phase=trace.max(0).clip(0).tolist(),
               push_ticks=(trace==3).sum(0).tolist(),
               exit_type=(-trace.min(0)).clip(0).tolist(),
               exit_tick=np.where((trace<0).any(0),(trace<0).argmax(0),-1).tolist(),
               candidate_trackers=0)
    dr=runner.arena.dr_params.numpy().reshape(len(arms),len(RIVALS_),layouts,2,-1)
    if not np.all(dr==dr[:1,:1,:,:1]):
        raise RuntimeError("Different domain shifts on a paired layout")
    raw["dr_params"]=dr[0,0,:,0].tolist()
    return raw


def main(stage):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA necessary")
    first,layouts=STAGES[stage]
    out=OUT/stage
    out.mkdir(parents=True,exist_ok=True)
    arms=list(NAMES)
    paths=[Path(__file__),ROOT/"g4_lane.py",ROOT/"g3_race.py",ROOT/"skills.py",ROOT/"arena_v2.py",
           ROOT/"match_runner.py",ROOT/"strategy_trials.py",ROOT/"policy_net.py",ROOT/"obs_builder.py",
           ROOT/"belief.py",ROOT/"opponent_model.py",ROOT/"hysteresis_switcher.py",ROOT.parent/"win_lab"/"warp_match.py",
           ROOT.parent/"win_lab"/"device_arena.py",*(MODELS[m] for m in ("ppo","br2","br3"))]
    if stage!="dev":
        lock=OUT/"selection.json"
        sel=json.loads(lock.read_text("utf8"))
        if sel["criterion"]!=CRITERION or sel["winner"] not in NAMES[2:]:
            raise ValueError("Selection mismatch")
        paths.extend([lock,ROOT/"g4_report.py"])
        for k,h in sel["hashes"].items():
            if digest(ROOT/k)!=h:
                raise ValueError(k)
        arms=["ppo","lane",sel["winner"]]
    n=len(arms)*len(RIVALS_)*layouts*2
    setup=dict(arms=arms,opponents=list(RIVALS_),seeds=[first,first+10000],layouts=layouts,
               order="arm, opponent, layout, candidate red then white",
               mode="gold first event, both camera only, shared localization",
               criterion=CRITERION,device=torch.cuda.get_device_name(),dr_seed=first+17381,
               sha256={str(p.relative_to(ROOT.parent)):digest(p) for p in paths})
    manifest=out/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8"))!=setup:
        raise ValueError("Protocol mismatch")
    save(manifest,setup)
    runner=None
    for i,tag in enumerate(("standard","dr")):
        dest=out/(tag+".json")
        if dest.exists():
            continue
        t0=monotonic()
        print("Start",stage,tag,n,setup["device"],flush=True)
        if runner is None:
            runner=MatchRunner(n,shared_localization=True)
        raw=trial(runner,layouts,tag,setup["seeds"][i],setup["dr_seed"],arms)
        raw["seconds"]=round(monotonic()-t0,1)
        save(dest,raw)
        print("Finished",stage,tag,sum(raw["valid"]),raw["seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=STAGES)
    main(**vars(p.parse_args()))
