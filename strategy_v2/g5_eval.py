"""GPU paired live-option training trials and independently frozen validation.

Batch cap 480. Separate subprocesses are unnecessary: one arena is reused
for all four training or all six validation batches.
"""
import argparse
import json
from pathlib import Path
from time import monotonic
import torch
import warp as wp
import numpy as np

from strategy_v2.g3_train import digest
from strategy_v2.g5_option import observe,eligible,route,FEATURES,START,STOP
from strategy_v2.paired_review import MODELS,ROOT,MatchRunner,save
from strategy_v2.strategy_trials import RIVALS
from strategy_v2.arena_v2 import DomainRandomizationConfig

OUT=ROOT/"results"/"g5"
RIVALS_=("ppo","br2","br3","raid","buzzer")
LAYOUTS=24
STAGES={"train":(19300000,2),"confirm":(19400000,3)}
SNAPSHOTS=(START,34,40,53)
N=2*len(RIVALS_)*LAYOUTS*2


def trial(runner,tag,seed,drseed,policy=None):
    seeds,pairs,sensors=[],[],[]
    us="nn:"+str(MODELS["ppo"])
    # Reverse arm order in alternating batches to control for slot-dependent drift.
    treatment_first=((seed%10000)//LAYOUTS)%2==1
    for a in range(2):
        for o in RIVALS_:
            for j in range(LAYOUTS):
                for direction in (1,-1):
                    seeds.append(seed+j)
                    pairs.append((us,RIVALS[o])[::direction])
                    sensors.append((False,False))
    b=runner.skills
    execute=b.execute
    n=len(seeds)
    ix=torch.arange(n,device=runner.device)
    s=ix%2
    slot=(ix,s)
    mask_arm=(np.arange(n)<n//2)==treatment_first
    state=torch.zeros((n,2),device=runner.device)
    logs=torch.zeros((STOP-START+1,n),device=runner.device,dtype=torch.int32)
    mem={}
    torch.cuda.synchronize()
    def act(cars,kin,ticks,active,mask,chosen,switch,cmd):
        i=runner.arena._controls
        if i+4 in SNAPSHOTS or i in SNAPSHOTS or START<=i<=STOP:
            car=wp.to_torch(cars)[slot]
            opp=wp.to_torch(kin)[slot]
            valid=wp.to_torch(active)[ix].bool()
            if i+4 in SNAPSHOTS:
                mem["prev"]=car[:,:2].clone()
            if i in SNAPSHOTS:
                x0=observe(*(q.cpu().numpy() for q in (car,opp,wp.to_torch(runner.belief.tracks)[slot],
                       s,mem["prev"],wp.to_torch(b.exec_skill)[slot],wp.to_torch(b.exec_meta)[slot])))
                alive=valid.cpu().numpy()
                mem[i]=np.where(alive[:,None],x0,0.)
                mem["live"+str(i)]=alive
        if START<=i<=STOP:
            start=None
            if i==START:
                use=eligible(mem[i]) & mem["live"+str(i)]
                value=np.ones(n) if policy is None else policy(mem[i])
                if value.shape!=(n,) or not np.isfinite(value).all():
                    raise ValueError("Invalid policy")
                mem["elig"]=use
                mem["value"]=value
                start=torch.as_tensor(mask_arm & use & (value>0),device=runner.device)
            on,release,x,y=route(torch,i,car,opp,s,state,start)
            on &= valid
            release &= valid
            logs[i-START]=on.int()-release.int()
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
            set_if(b.best_pphase,(*slot,10),on,3)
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


    def order(raw):
        v=np.asarray(raw).reshape(2,n//2,-1)
        a=v[::-1] if treatment_first else v
        return a.reshape(np.asarray(raw).shape).tolist()
    raw={k:order(d[k]) for k in ("winner","gold_time","valid","health","score")}
    trace=logs.cpu().numpy().T
    raw.update(risk=order(d["foul_counts"][np.arange(n),np.arange(n)%2]),
               push_ticks=order((trace>0).sum(1)),released=order((trace<0).any(1)),
               eligible=order(mem["elig"]),value=order(mem["value"]),
               live=[order(mem["live"+str(i)]) for i in SNAPSHOTS],
               x=[order(mem[i]) for i in SNAPSHOTS],
               candidate_trackers=0,first_seed=seed,dr_seed=drseed,treatment_first=treatment_first)
    dr=runner.arena.dr_params.numpy().reshape(2,len(RIVALS_),LAYOUTS,2,-1)
    if not np.all(dr==dr[:1,:1,:,:1]):
        raise RuntimeError("Domain mismatch")
    if np.any(np.asarray(raw["push_ticks"])[:n//2]):
        raise RuntimeError("Control was changed")
    return raw


def main(stage):
    if not torch.cuda.is_available() or N>480:
        raise RuntimeError("GPU required, max 480")
    first,blocks=STAGES[stage]
    out=OUT/stage
    out.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/"g5_option.py",ROOT/"skills.py",ROOT/"arena_v2.py",ROOT/"g3_train.py",
           ROOT/"match_runner.py",ROOT/"strategy_trials.py",ROOT/"policy_net.py",ROOT/"obs_builder.py",
           ROOT/"belief.py",ROOT/"opponent_model.py",ROOT/"hysteresis_switcher.py",ROOT.parent/"win_lab"/"warp_match.py",
           ROOT.parent/"win_lab"/"device_arena.py",*(MODELS[m] for m in ("ppo","br2","br3"))]
    policy=None
    if stage=="confirm":
        from strategy_v2.g5_fit import load_policy
        policy=load_policy()
        paths.extend([OUT/"model.json",ROOT/"g5_fit.py",ROOT/"g5_report.py"])
    setup=dict(opponents=list(RIVALS_),first_seed=first,layouts=LAYOUTS,blocks=blocks,snapshots=list(SNAPSHOTS),
               features=list(FEATURES),stage=stage,arms=["ppo","commit" if policy is None else "gate"],
               order="ppo then candidate, opponent, layout, candidate red then white",
               mode="gold first event both cameras shared localization, 3.9s choice, 6.3s cap",
               primary="paired pure win rate in all six held-out batches vs PPO",
               device=torch.cuda.get_device_name(),
               sha256={str(p.relative_to(ROOT.parent)):digest(p) for p in paths})
    manifest=out/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8"))!=setup:
        raise ValueError("Protocol mismatch")
    save(manifest,setup)
    runner=None
    for j in range(blocks):
        for i,tag in enumerate(("standard","dr")):
            dest=out/(str(j)+"_"+tag+".json")
            if dest.exists():
                continue
            t0=monotonic()
            free=torch.cuda.mem_get_info()[0]//2**20
            print("Start",stage,j,tag,N,setup["device"],"free",free,"MiB",flush=True)
            if runner is None:
                if free<3000:
                    raise RuntimeError("Less than 3000 MiB free")
                runner=MatchRunner(N,shared_localization=True)
            raw=trial(runner,tag,first+i*10000+j*LAYOUTS,first+17381+j,policy)
            raw["seconds"]=round(monotonic()-t0,1)
            raw["torch_reserved_mib"]=round(torch.cuda.max_memory_reserved()/2**20,2)
            raw["warp_high_mib"]=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2) if hasattr(wp,"get_mempool_used_mem_high") else None
            save(dest,raw)
            print("Finished",stage,j,tag,sum(raw["valid"]),sum(raw["eligible"]),raw["seconds"],
                  raw["torch_reserved_mib"],raw["warp_high_mib"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=STAGES)
    main(**vars(p.parse_args()))
