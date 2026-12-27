"""Frozen matched experiments, including a duplicate control and first-event logs."""
import argparse
from itertools import product,combinations
from time import monotonic
import json
from pathlib import Path

import torch
import warp as wp
from strategy_v2.mind_arena import MindGames
from strategy_v2.feint_arena import config,RIVALS
from strategy_v2.gain_net import ROOT,OUT,PREV,digest,save,load
from strategy_v2.mind_net import load_model
from strategy_v2.mind_features import features
from strategy_v2.gain_plan import decide,NAMES,MEMORY

SETTINGS={"standard":(16500000,12,False),"dr":(16510000,12,True),"duels":(16520000,48,True)}
PLAN=OUT/"plan.json"


def freeze():
    if PLAN.exists():raise FileExistsError(PLAN)
    sources=[ROOT/(k+".py") for k in ("gain_arena","gain_plan","gain_net","mind_arena","mind_net",
        "mind_features","feint_motion","feint_plan","feint_arena","feint_report","exit_report","strategy_trials")]
    sources.extend((OUT/"model"/"gain.pt",OUT/"model"/"fit.json",PREV/"model"/"ensemble.pt"))
    save(PLAN,dict(arms=NAMES,opponents=RIVALS,settings=SETTINGS,
          primary="gain vs read, final wins, both colors complete, domain-stratified paired layout bootstrap",
          secondary="strike vs read, same. repeat vs read is a duplicate control. Duels compare regulation only.",
          files={p.relative_to(ROOT).as_posix():digest(p) for p in sources}))


def check():
    spec=json.loads(PLAN.read_text("utf8"))
    for k,v in spec["files"].items():
        if digest(ROOT/k)!=v:raise ValueError(k)


class Match(MindGames):
    def setup(self,args,pairs,external):
        super().init(args,[("read",b if external else "read") for a,b in pairs],external)
        self.other=2*self.idx+1-self.side
        self.external=external
        self.bots=self.player if external else torch.cat((self.player,self.other))
        plans=[NAMES.index(a) for a,b in pairs]
        if not external:plans+=[NAMES.index(b) for a,b in pairs]
        self.profiles=torch.tensor(plans,device=self.device,dtype=torch.int32).repeat_interleave(args.layouts*2)
        self.observer=load_model(PREV/"model")
        self.gain=load()
        self.extra=torch.zeros_like(self.hist)
        self.memory=torch.zeros((len(self.bots),MEMORY),device=self.device)
        self.event=torch.zeros((self.n,14),device=self.device)
        self.event[:,0]=-1.

    def control(self,t,car,k,sums):
        if t%2==0:
            h=self.hist
            if not self.external:
                r=features(torch,t*.15,self.ctx,self.now,car,k,sums,self.teams,self.old,self.prev_cmd)
                self.extra.copy_(torch.roll(self.extra,-1,1))
                self.extra[:,-1]=r[self.other]
                h=torch.cat([h,self.extra])
            p,_=self.observer(h)
            self.adv,self.unc=self.gain(h,p)
        ix=self.bots
        args=[x[ix] for x in (self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)]
        before=args[-1][:,0].clone()
        m,f,values,picked=decide(torch,self.profiles,t*.15,*args,self.adv,self.unc,self.memory)
        self.state[ix]=args[-1]
        act=torch.full_like(self.code,-1)
        wing=torch.ones_like(self.code)
        act[ix]=m.int()
        wing[ix]=f.int()
        # One-way observer of realized consequences. Nothing below goes to the policy.
        self.record(t,before[:self.n],args[-1][:self.n,0],picked[:self.n])
        return act,wing

    def record(self,t,before,stage,choice):
        e=self.event
        # Record first intervention, including a decision to remain on base.
        first=(e[:,0]<0)&((before==0)|(before==8))&(((stage!=0)&(stage!=8))|(choice>=0))
        peek=self.telemetry()
        margin=peek[:,2]-peek[:,3]
        e[:,0]=torch.where(first,t,e[:,0])
        e[:,1]=torch.where(first,self.memory[:self.n,7],e[:,1])
        e[:,2]=torch.where(first,margin,e[:,2])
        elapsed=t-e[:,0]
        within=(e[:,0]>=0)&(elapsed>0)&(elapsed<=32)
        open_zone=(peek[:,0]<=2.18)|(peek[:,1].abs()>=.53)
        e[:,3]+=(within&open_zone).float()*.15
        e[:,4]+=within&((stage==4)|(stage==6))&(stage!=before)
        e[:,5]=torch.where(within,margin,e[:,5])
        e[:,6]=torch.where(within,peek[:,2],e[:,6])
        e[:,7]=torch.where(within,peek[:,3],e[:,7])
        e[:,8]+=within.float()
        e[:,9]=torch.where(first,peek[:,2],e[:,9])
        e[:,10]=torch.where(first,peek[:,3],e[:,10])
        e[:,11]=torch.where(first,open_zone.float(),e[:,11])
        e[:,12]=torch.where(within,open_zone.float(),e[:,12])
        e[:,13]+=within&open_zone&(margin>e[:,2])


def golden(tag,meta,seed,n,dr):
    path=OUT/(tag+"_gold")
    spec=json.loads((path/"manifest.json").read_text("utf8"))
    for k,v in dict(golden=True,models=["ppo"],first_seed=seed,layouts=n,dr=dr,opponents=RIVALS).items():
        if spec[k]!=v:raise ValueError(k)
    for k,v in spec["sha256"].items():
        if digest(ROOT.parent/k)!=v:raise ValueError(k)
    gold=json.loads((path/"ppo.json").read_text("utf8"))
    meta["gold"]=digest(path/"ppo.json")
    return {k:gold[k]*len(NAMES) for k in ("winner","valid")}


@torch.no_grad()
def run(tag):
    check()
    seed,n,dr=SETTINGS[tag]
    external=tag!="duels"
    args=argparse.Namespace(seed=seed,layouts=n,dr=dr,name=tag)
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    if (folder/"games.json").exists():raise FileExistsError(folder)
    pairs=list(product(NAMES,RIVALS) if external else combinations(NAMES[:3],2))
    meta=config(args,pairs)
    meta.update(primary="gain vs read",plan=digest(PLAN),external=external)
    gold=golden(tag,meta,seed,n,dr) if external else None
    save(folder/"manifest.json",meta)
    start=monotonic()
    g=Match(len(pairs)*n*2,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.setup(args,pairs,external)
        for t in range(g.arena.max_control_steps):
            g.tick(t)
            if t%200==199:
                torch.cuda.synchronize()
                print(tag,t+1,round(monotonic()-start,1),flush=True)
        res=g.result(gold)
        res.update(memory=g.memory[:g.n],event=g.event)
        if not external:res["other_memory"]=g.memory[g.n:]
        data={k:v.tolist() for k,v in res.items()}
        data["seconds"]=round(monotonic()-start,2)
        save(folder/"games.json",data)
        print(tag,g.n,int((res["points"]>=0).sum()),data["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=("freeze",*SETTINGS))
    a=p.parse_args()
    freeze() if a.name=="freeze" else run(a.name)
