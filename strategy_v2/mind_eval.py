"""GPU round robin + fresh benchmark. Outcomes are evaluated only after play."""
import argparse
import json
from itertools import combinations,product
from time import monotonic

import torch
import warp as wp

from strategy_v2.feint_arena import config,digest,save,ROOT,RIVALS
from strategy_v2.mind_arena import MindGames,OUT
from strategy_v2.mind_features import features
from strategy_v2.mind_plan import decide,PROFILES,MEMORY
from strategy_v2.mind_net import load_model

SETTINGS={"self":(16150000,40,True),"standard":(16200000,12,False),"dr":(16210000,12,True)}


class League(MindGames):
    def start(self,args,pairs,external):
        super().init(args,[("read",b if external else "read") for a,b in pairs],external=external)
        self.external=external
        self.model=load_model(OUT/"model")
        self.other=2*self.idx+1-self.side
        self.players=self.player if external else torch.cat((self.player,self.other))
        profs=[PROFILES.index(a) for a,b in pairs]
        if not external:
            profs += [PROFILES.index(b) for a,b in pairs]
        self.profiles=torch.tensor(profs,device=self.device,dtype=torch.int32).repeat_interleave(args.layouts*2)
        self.memory=torch.zeros(len(self.players),MEMORY,device=self.device)
        self.extra=torch.zeros_like(self.hist)
        self.mslog=torch.empty((400,self.n,4),device=self.device)

    def control(self,t,car,k,sums):
        slots=self.players
        if not t%2:
            if self.external:
                hist=self.hist
            else:
                h=features(torch,t*.15,self.ctx,self.now,car,k,sums,self.teams,self.old,self.prev_cmd)
                self.extra.copy_(torch.roll(self.extra,-1,1))
                self.extra[:,-1]=h[self.other]
                hist=torch.cat((self.hist,self.extra))
            self.pred,self.sd=self.model(hist)
        inputs=[x[slots] for x in (self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)]
        m,f,values,selected=decide(torch,self.profiles,t*.15,*inputs,self.pred,self.sd,self.memory)
        self.state[slots]=inputs[-1]
        if not t%2:
            self.mslog[t//2]=torch.stack((self.pred[:self.n,0,1,:5].argmax(1),
                         self.pred[:self.n,1:,1,7].amax(1),m[:self.n],selected[:self.n]),1)
        modes=torch.full_like(self.code,-1)
        flank=torch.ones_like(modes)
        modes[slots]=m.int()
        flank[slots]=f.int()
        return modes,flank


def base_gold(args,meta):
    folder=OUT/(args.name+"_gold")
    spec=json.loads((folder/"manifest.json").read_text("utf8"))
    if any(spec[k]!=v for k,v in dict(opponents=RIVALS,layouts=args.layouts,first_seed=args.seed,
                                     golden=True,dr=args.dr,models=["ppo"]).items()):
        raise ValueError("gold settings")
    for k,v in spec["sha256"].items():
        if digest(ROOT.parent/k)!=v:
            raise ValueError(k)
    meta["gold_hash"]=digest(folder/"ppo.json")
    raw=json.loads((folder/"ppo.json").read_text("utf8"))
    return {k:raw[k]*len(PROFILES) for k in ("valid","winner")}


@torch.no_grad()
def run(tag):
    started=monotonic()
    seed,n,dr=SETTINGS[tag]
    args=argparse.Namespace(seed=seed,layouts=n,dr=dr,name=tag)
    external=tag!="self"
    pairs=list(product(PROFILES,RIVALS) if external else combinations(PROFILES,2))
    meta=config(args,pairs)
    meta.update(protocol=tag,profiles=PROFILES,models=["br2","flow","reaction"],
                primary="value vs read",secondary=["gate vs read","cover vs read"])
    for name in ("mind_eval","mind_features","mind_plan","mind_arena","mind_net"):
        meta["sha256"]["strategy_v2/"+name+".py"]=digest(ROOT/(name+".py"))
    meta["model"]=digest(OUT/"model"/"ensemble.pt")
    folder=OUT/tag
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"games.json").exists():
        raise FileExistsError(folder)
    gold=base_gold(args,meta) if external else None
    save(folder/"manifest.json",meta)
    g=League(n*2*len(pairs),shared_localization=True)
    print(tag,g.n,"worlds",flush=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.start(args,pairs,external)
        for tick in range(g.arena.max_control_steps):
            g.tick(tick)
            if tick%200==199:
                torch.cuda.synchronize()
                print(tag,tick+1,round(monotonic()-started,1),flush=True)
        result=g.result(gold)
        result["mind"]=g.memory[:g.n]
        if not external:
            result["other_mind"]=g.memory[g.n:]
        data={k:v.tolist() for k,v in result.items()}
        data["seconds"]=round(monotonic()-started,2)
        torch.save(g.mslog.cpu(),folder/"predictions.pt")
        save(folder/"games.json",data)
        print(tag,"valid",int((result["points"]>=0).sum()),"seconds",data["seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=tuple(SETTINGS))
    run(p.parse_args().tag)
