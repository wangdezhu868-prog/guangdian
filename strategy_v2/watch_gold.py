"""Separate tiebreaks for the eight external policies in each frozen Mini test."""
import argparse,time
from strategy_v2.watch_collect import OUT,SETS,ROOT,RIVALS,save,read,setup,digest,check_model
from strategy_v2.strategy_trials import trial,ClosingSkills,MatchRunner,protocol

def generate(name):
    seed,dr,n=SETS[name]
    p=OUT/(name+"_gold.json")
    if p.exists():raise FileExistsError(name)
    info=setup()
    base=protocol()
    t0=time.monotonic()
    m=2*n*len(RIVALS)
    runner=MatchRunner(m,shared_localization=True)
    runner.skills=ClosingSkills(m)
    check_model(runner.arena.model)
    z=trial(runner,["ppo"],list(RIVALS),seed,n,True,dr)
    meta=dict(info=info,seed=seed+800000,dr=dr,n=n,policies=list(RIVALS),sha=base["sha256"],
              source=digest(ROOT/"watch_gold.py"),trial=digest(ROOT/"strategy_trials.py"),
              sensors="PPO with camera, rival with lidar. Gold trials, no mixed internal roles.",
              result=z,seconds=time.monotonic()-t0)
    assert len(z["valid"])==m
    print(name,sum(z["valid"]),m,meta["seconds"])
    save(p,meta)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("tag",choices=["verify","dr"])
    generate(a.parse_args().tag)
