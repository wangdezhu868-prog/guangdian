"""Frozen four-policy allocation. Sensor-only inference, symmetric self play.
The additional parameters are trained before starting any regular match.
"""
import argparse
from itertools import combinations
from time import monotonic
import json
from pathlib import Path
import numpy as np
import torch
import warp as wp
from strategy_v2.gain_arena import Match,check,PLAN as BASE,save,digest,config,ROOT,RIVALS
from strategy_v2.adapt_plan import PLANS,LABELS,LOG,decide
from strategy_v2.adapt_net import H,MEMBERS,OUT,load
from strategy_v2.mind_features import features

SETTINGS={"standard":(16800000,16,False),"dr":(16810000,16,True),"league":(16820000,32,True)}
PLAN=OUT/"plan.json"

def fetch(path):return json.loads(path.read_text("utf8"))

def allocation(tag):
    # Balanced Latin squares across four layouts and rotation by color, no role
    # dependence in the policy. Assign permutations independently per rival.
    seed,n,_=SETTINGS[tag]
    rng=np.random.default_rng(seed+47)
    k=len(PLANS)
    rows=np.empty((k,len(RIVALS),n,2),int)
    for o in range(len(RIVALS)):
        for j in range(0,n,k):
            a=rng.permutation(k)
            b=rng.permutation(k)
            c=rng.permutation(k)
            shift=rng.integers(1,k)
            for i in range(k):
                for side in (0,1):
                    rows[:,o,j+i,side]=a[(b+c[i]+side*shift)%k]
    assert (np.sort(rows,axis=0)==np.arange(k)[:,None,None,None]).all()
    assert (rows[...,0]!=rows[...,1]).all()
    for i in range(k):assert ((rows==i).sum(2)==n//k).all()
    return rows


def spec():
    check()
    files=[ROOT/(k+".py") for k in ("adapt_net","adapt_eval","adapt_collect","adapt_arena","adapt_plan",
             "adapt_report","arena_v2","feint_arena","gain_plan","gain_arena","mind_arena","mind_features","exit_rollout")]
    files+=[OUT/"model"/k for k in ("route.json","fit.json","net.pt","adapt.onnx")]
    return json.loads(json.dumps(dict(settings=SETTINGS,plans=PLANS,rivals=RIVALS,base=digest(BASE),
       files={p.relative_to(ROOT).as_posix():digest(p) for p in files},
       primary="switch vs gain, final wins; 95% paired board bootstrap within domain, require lower bound above zero. Keep both colors if all four complete. Never pool previous results.",
       secondary="react vs gain and both vs read. Safety and draws separately. League is regulation only. No simulator role, true positions, score or commands as inputs.",
       allocation={tag:allocation(tag).tolist() for tag in ("standard","dr")})))


class Adaptive(Match):
    def prepare_profiles(self,args,pairs,external,dst):
        super().setup(args,[("read",b if external else "read") for _,b in pairs],external)
        m=len(self.bots)
        if external:
            ix=allocation(args.name) if args.name!="smoke" else np.arange(m)%4
            self.profiles=torch.tensor(ix,dtype=torch.int32,device=self.device).flatten()
        else:
            arms=[PLANS.index(a) for a,b in pairs]+[PLANS.index(b) for a,b in pairs]
            self.profiles=torch.tensor(arms,dtype=torch.int32,device=self.device).repeat_interleave(2*args.layouts)
        self.opponent=load(dst=dst)
        params=fetch(dst/"route.json")
        assert tuple(params["roles"])==tuple(RIVALS)==LABELS
        assert digest(dst/"net.pt")==params["model"]
        self.payoff=torch.tensor(params["payoff"],dtype=torch.float32,device=self.device)
        self.floor=torch.tensor(params["floor"],dtype=torch.float32,device=self.device)
        self.hx=torch.zeros((MEMBERS,m,H),device=self.device)
        self.cx=self.hx.clone()
        self.log=torch.zeros((m,LOG),device=self.device)
        self.at=[]

    def control(self,t,car,k,sums):
        ix=self.bots
        if t%2==0:
            h=self.hist
            if not self.external:
                r=features(torch,t*.15,self.ctx,self.now,car,k,sums,self.teams,self.old,self.prev_cmd)
                self.extra.copy_(torch.roll(self.extra,-1,1))
                self.extra[:,-1]=r[self.other]
                h=torch.cat([h,self.extra])
            p,_=self.observer(h)
            self.adv,self.unc=self.gain(h,p)
            self.style,self.reply,self.hx,self.cx=self.opponent(h[:,-1],self.hx,self.cx,p)
            if t in (40,80,132,200,300,400,600,740):
                # Output-only probes: style and 3s forecast across all six actions.
                self.at.append(torch.cat([self.style,self.reply[:,:,1,:].flatten(1)],1))
        args=[x[ix] for x in (self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)]
        m,f,_,_=decide(torch,self.profiles,t*.15,*args,self.adv,self.unc,self.memory,self.style,
                      self.reply,self.payoff,self.floor,self.log)
        self.state[ix]=args[-1]
        act=torch.full_like(self.code,-1)
        wing=torch.ones_like(self.code)
        act[ix]=m.int()
        wing[ix]=f.int()
        return act,wing


def golddata(meta,tag):
    seed,n,dr=SETTINGS[tag]
    folder=OUT/(tag+"_gold")
    spec=fetch(folder/"manifest.json")
    for key,value in dict(first_seed=seed,golden=True,models=["ppo"],opponents=list(RIVALS),dr=dr,layouts=n).items():
        assert spec[key]==value,key
    for k,h in spec["sha256"].items():assert digest(ROOT.parent/k)==h,k
    meta["gold"]=digest(folder/"ppo.json")
    data=fetch(folder/"ppo.json")
    return {k:data[k]*len(PLANS) for k in ("winner","valid")}


@torch.no_grad()
def run(tag):
    if tag=="freeze":
        if PLAN.exists():raise FileExistsError(PLAN)
        save(PLAN,spec())
        print("sealed",digest(PLAN))
        return
    smoke=tag in ("smoke","smoke_play")
    if not smoke:assert fetch(PLAN)==spec()
    seed,n,dr=(16792000,1,True) if smoke else SETTINGS[tag]
    external=tag not in ("league","smoke_play")
    args=argparse.Namespace(name=tag,seed=seed,layouts=n,dr=dr)
    pairs=([("assigned",o) for o in RIVALS]*len(PLANS) if external else list(combinations(PLANS,2)))
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    if not smoke and (folder/"games.json").exists():raise FileExistsError(folder)
    meta=config(args,pairs)
    meta.update(external=external,plan="dry" if smoke else digest(PLAN),
                probes=[6,12,19.8,30,45,60,90,111],primary="see plan, assigned policy is a per-game permutation")
    gold=golddata(meta,tag) if external and not smoke else None
    if not smoke:save(folder/"manifest.json",meta)
    g=Adaptive(len(pairs)*2*n,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.prepare_profiles(args,pairs,external,OUT/("smoke_model" if smoke else "model"))
        if external:
            q=wp.to_torch(g.arena.data.qpos).reshape(len(PLANS),-1,wp.to_torch(g.arena.data.qpos).shape[1])
            assert (q==q[:1]).all()
        start=monotonic()
        for t in range(146 if smoke else g.arena.max_control_steps):
            g.tick(t)
            if t%200==199:
                torch.cuda.synchronize()
                print(tag,t+1,round(monotonic()-start,1),flush=True)
        probe=torch.stack(g.at,1)
        assert torch.isfinite(probe).all() and torch.isfinite(g.log).all()
        assert (g.log[:,0]==g.memory[:,0]).all()
        assert (g.log[:,1]+g.log[:,2]==g.log[:,0]).all()
        forced=g.profiles==3
        assert not g.memory[forced,1:5][:,[0,2,3]].any()
        if smoke:
            print(tag,"OK",g.n,g.log.sum(0).tolist(),probe.shape)
            return
        res=g.result(gold)
        res.update(log=g.log,assignment=g.profiles,memory=g.memory,side=g.side)
        data={k:v.tolist() for k,v in res.items()}
        np.save(folder/"probe.npy",probe.cpu().numpy(),allow_pickle=False)
        data.update(seconds=round(monotonic()-start,2),probes=digest(folder/"probe.npy"),
                    manifest=digest(folder/"manifest.json"))
        save(folder/"games.json",data)
        print("finished",tag,g.n,int((res["points"]>=0).sum()),data["seconds"])

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tag",choices=(*SETTINGS,"freeze","smoke","smoke_play"))
    run(cli.parse_args().tag)
