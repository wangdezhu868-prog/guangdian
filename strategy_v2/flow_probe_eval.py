"""Independent online close-up inspection trial. No changes to frozen controller hashes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import warp as wp

from strategy_v2.flow_arena import OUT, FlowArena, manifest, T, digest
from strategy_v2.flow_eval import Duel, stats
from strategy_v2.flow_probe import inspection
from strategy_v2.paired_review import save


class Pair(Duel):
    def __init__(self, args, runner, n):
        # Apply exactly the same selected profile to both members before the extra inspection.
        args.arms=["static",args.profile]
        super().__init__(args, runner,n)
        self.pair_n=n
        wp.to_torch(runner.skills.profile)[runner.slots]=0
        self.used=torch.zeros(n,dtype=torch.bool,device=runner.device)
        self.finished=torch.zeros_like(self.used)

    def __call__(self,t,inputs,car,kin,sums,prev,age,side):
        from strategy_v2.flow_plan import decide
        if inputs is not None:
            self.ctx=inputs[1]
            self.now,self.future,self.hidden=self.model(*inputs,self.hidden)
            self.suspended.zero_()
        self.suspended |= kin[:,4]>=.45
        action,u=decide(torch,self.arms[1],t*.15,self.ctx,self.now,self.future,car,kin,sums,prev,age,side)
        sl=slice(self.pair_n,None)
        a,self.used,completed=inspection(torch,self.used,action[sl],t*.15,self.ctx[sl],self.now[sl],
                                        car[sl],kin[sl],sums[sl],prev[sl],age[sl],side[sl])
        self.finished |= completed
        action[sl]=a
        self.act[t]=torch.where(self.suspended,1,action)
        if inputs is not None:
            self.log["now"][t//2]=self.now
            self.log["values"][t//2]=u
            self.log["options"][t//2]=self.future
        return self.act[t]


@torch.no_grad()
def run(root, name):
    src=root/(name+"_gold")
    meta=json.loads((src/"manifest.json").read_text("utf8"))
    gold=json.loads((src/"ppo.json").read_text("utf8"))
    folder=root/name
    if (folder/"summary.json").exists():
        raise FileExistsError(folder)
    folder.mkdir(exist_ok=True,parents=True)
    frozen=json.loads((root/"selection.json").read_text("utf8"))
    args=SimpleNamespace(seed=meta["first_seed"],dr=meta["dr"],opponents=meta["opponents"],layouts=meta["layouts"],
                         root=root,profile=frozen["candidate"],arms=["base","inspection"])
    info=manifest(args,["flow_probe","flow_probe_eval","flow_eval","flow_plan","flow_net"])
    if not meta["golden"] or meta["models"]!=["ppo"] or any(
            info["sha256"][k]!=v for k,v in frozen["sha256"].items()) or digest(root/"model.pt")!=frozen["model_sha256"]:
        raise ValueError("Changed controls")
    info.update(profile=args.profile,gold_sha256=digest(src/"ppo.json"),model_sha256=frozen["model_sha256"])
    n=args.layouts*len(args.opponents)*2
    args.opponents=args.opponents*2
    sim=FlowArena(n*2,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(sim.dev))):
        sim.init(args)
        ctl=Pair(args,sim,n)
        for t in range(T*2):
            if t%2==0:
                ctl.record(t//2)
            sim.tick(t,ctl)
        data=sim.end({k:gold[k]*2 for k in ("winner","valid")})
        raw={}
        for i,key in enumerate(("static","probe")):
            s=slice(i*n,(i+1)*n)
            raw[key]={k:data[k][s] for k in ("score","points","health","risk")}
            raw[key]["plans"]=ctl.act[:,s]
        report=stats(raw,args.layouts)
        report["used"]=ctl.used.int().tolist()
        report["finished"]=ctl.finished.int().tolist()
        sl=slice(n,None)
        log={k:v[:,sl].contiguous().cpu() for k,v in {**sim.trace,**ctl.log}.items()}
        log["labels"]=torch.stack([wp.to_torch(sim.arena._colors)[sl]-1,
                                  wp.to_torch(sim.arena._values)[sl]],-1).cpu()
        torch.save(log,folder/"probe.pt")
        save(folder/"manifest.json",info)
        save(folder/"raw.json",{k:{a:v.tolist() for a,v in d.items()} for k,d in raw.items()})
        save(folder/"summary.json",report)
        print(name,"activated/finished",sum(report["used"]),sum(report["finished"]),
              "control/inspection",report["static"]["pct"],report["probe"]["pct"],report["probe"]["paired"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    args=p.parse_args()
    for name in ("probe","probe_dr"):
        run(args.root,name)
