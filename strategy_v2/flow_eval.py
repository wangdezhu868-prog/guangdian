"""Matched full closed-loop evaluation against the previous bank-after-20s strategy."""
import argparse
from pathlib import Path
from time import monotonic
import json
import copy

import torch
import warp as wp

from strategy_v2.flow_arena import OUT, T, FlowArena, manifest, digest
from strategy_v2.flow_net import Predictor, Step, H
from strategy_v2.flow_plan import decide, NAMES, PROFILES
from strategy_v2.exit_stats import _count, _comparison
from strategy_v2.paired_review import save
from strategy_v2.closing import PROFILES as BANK


class Duel:
    def __init__(self, args, runner, n):
        self.runner=runner
        self.n=n
        self.arms=args.arms
        self.model=Step(Predictor()).cuda().eval()
        self.model.model.load_state_dict(torch.load(args.root/"model.pt",map_location="cuda",weights_only=True))
        self.hidden=torch.zeros((1,runner.n,H),device=runner.device)
        def empty(*shape):
            return torch.empty((T,runner.n,*shape),device=runner.device)
        self.log=dict(now=empty(6), values=empty(6), xy=empty(34,2), options=empty(6,3,5))
        self.act=torch.zeros((T*2,runner.n),device=runner.device,dtype=torch.int32)
        self.suspended=torch.zeros(runner.n,device=runner.device,dtype=torch.bool)
        prof=wp.to_torch(runner.skills.profile)
        prof[runner.idx[:n],runner.side[:n]]=BANK["after20_bank4"]

    def __call__(self,t,inputs,car,kin,sums,prev,age,side):
        if inputs is not None:
            self.ctx=inputs[1]
            self.now,self.future,self.hidden=self.model(*inputs,self.hidden)
            self.suspended.zero_()
        self.suspended |= kin[:,4]>=.45
        result=self.act[t]
        for i,profile in enumerate(self.arms[1:],1):
            s=slice(i*self.n,(i+1)*self.n)
            mode,u=decide(torch,profile,t*.15,self.ctx[s],self.now[s],self.future[s],car[s],kin[s],
                          sums[s],prev[s],age[s],side[s])
            result[s]=torch.where(self.suspended[s],1,mode).int()
            if inputs is not None:
                self.log["values"][t//2,s]=u
        if inputs is not None:
            j=t//2
            self.log["values"][j,:self.n].zero_()
            self.log["now"][j]=self.now
            self.log["options"][j]=self.future
        return result

    def record(self, i):
        # Read-only referee telemetry. Only called by the recorder, never by decide().
        q=wp.to_torch(self.runner.arena.data.qpos)
        self.log["xy"][i,:,:2]=q[:,:4].reshape(-1,2,2)*1000.
        self.log["xy"][i,:,2:]=q[:,4:].reshape(-1,32,3)[:,:,:2]*1000.


def stats(raw,layout):
    out={}
    for key,d in raw.items():
        p=d["points"].masked_fill(d["points"]<0,torch.nan)
        goal=d["score"].float()
        reg=(.5+.5*(goal[:,0]-goal[:,1]).sign()).masked_fill(~p.isfinite(),torch.nan)
        sample=dict(points=p,reg=reg,contact=(d["risk"]>0).any(-1),row=(d["plans"]==4).any(0).long())
        a=d["plans"]
        transitions=torch.bincount((a[:-1]*6+a[1:]).long().flatten(),minlength=36).view(6,6)
        out[key]=dict(**_count(p),reg=_count(reg),contact=int((sample["contact"]&p.isfinite()).sum()),
                      risk=d["risk"][p.isfinite()].sum(0).tolist(),transitions=transitions.tolist(),
                      games_per_intent=[int((a==i).any(0).sum()) for i in range(6)],
                      seconds_per_game=[round(float((a==i).float().sum(0).mean()*.15),2) for i in range(6)],
                      changes_per_game=round(float((a[1:]!=a[:-1]).sum(0).float().mean()),2))
        if key=="static":
            base=sample
        else:
            out[key]["paired"]=_comparison(sample,base,layout)
    return out


@torch.no_grad()
def play(args):
    folder=args.root/args.name
    src=folder.with_name(folder.name+"_gold")
    meta=json.loads((src/"manifest.json").read_text("utf8"))
    gold=json.loads((src/"ppo.json").read_text("utf8"))
    assert meta["golden"] and meta["models"]==["ppo"] and meta["gold_offset"]==800000
    args.seed,args.layouts,args.opponents,args.dr=(meta[k] for k in ("first_seed","layouts","opponents","dr"))
    if (folder/"summary.json").exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    info=manifest(args, ["flow_plan","flow_eval","flow_net"])
    if any(info["sha256"].get(k)!=v for k,v in meta["sha256"].items()):
        raise ValueError("Incompatible gold simulation files")
    info.update(arms=args.arms,gold_sha256=digest(src/"ppo.json"),model_sha256=digest(args.root/"model.pt"))
    if args.name.startswith("test"):
        frozen=json.loads((args.root/"selection.json").read_text("utf8"))
        if (args.arms!=["static",frozen["candidate"]] or frozen["sha256"]!=info["sha256"]
                or frozen["model_sha256"]!=info["model_sha256"]):
            raise ValueError("Frozen controller changed")
    n=args.layouts*2*len(args.opponents)
    batch=copy.copy(args)
    batch.opponents=args.opponents*len(args.arms)
    runner=FlowArena(n*len(args.arms),shared_localization=True)
    start=monotonic()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
        runner.init(batch)
        ctl=Duel(args,runner,n)
        for t in range(T*2):
            if t%2==0:
                ctl.record(t//2)
            runner.tick(t,ctl)
            if t%200==199:
                torch.cuda.synchronize()
                print(args.name,t+1,round(monotonic()-start,2),"s")
        data=runner.end({k:gold[k]*len(args.arms) for k in ("winner","valid")})
        raw={}
        for i,key in enumerate(args.arms):
            s=slice(i*n,(i+1)*n)
            raw[key]={k:data[k][s] for k in ("score","points","health","risk")}
            raw[key]["plans"]=ctl.act[:,s]
            if i:
                game={k:v[:,s].contiguous().cpu() for k,v in {**runner.trace,**ctl.log}.items()}
                game["labels"]=torch.stack([wp.to_torch(runner.arena._colors)[s]-1,
                                              wp.to_torch(runner.arena._values)[s]],-1).cpu()
                torch.save(game,folder/(key+".pt"))
        summary=stats(raw,args.layouts)
        save(folder/"raw.json",{k:{a:v.tolist() for a,v in d.items()} for k,d in raw.items()})
        save(folder/"manifest.json",info)
        save(folder/"summary.json",summary)
        for key,v in summary.items():
            print(key,v["pct"],v["contact"],v["changes_per_game"],v["games_per_intent"],
                  v.get("paired",{}).get("diff_pp"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("name")
    p.add_argument("--profiles",nargs="+",default=PROFILES,choices=PROFILES)
    args=p.parse_args()
    args.arms=["static",*args.profiles]
    play(args)
