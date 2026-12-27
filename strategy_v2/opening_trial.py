"""Outcome study of replacements at the first actual draw option. Fresh boards only.
Screen before allocating treatments. Eligibility is frozen even when replay drift
changes the opening on a repeat run. No intervention if read does not call draw.
"""
from argparse import ArgumentParser,Namespace
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import warp as wp
from strategy_v2.gain_arena import check,save,digest,config,ROOT,RIVALS,PLAN
from strategy_v2.arena_v2 import DomainRandomizationConfig
from strategy_v2.mind_arena import MindGames
from strategy_v2.mind_features import prime
from strategy_v2.feint_plan import step

DST=ROOT/"results"/"opening"
BOARD={"standard":(17000000,False),"dr":(17010000,True)}
N=64
T=134
POLICIES=["read","wait","repeat","direct"]
LOCK=DST/"plan.json"

def read(p):return json.loads(p.read_text("utf8"))

def protocol():
    check()
    return dict(plan=digest(PLAN),source=digest(Path(__file__)),domains={k:list(v) for k,v in BOARD.items()},
        n=N,time=T,policies=POLICIES,rivals=list(RIVALS),
        change="Only when the first read move at t=20.1 is stage 1. wait = prime base through 24.9, direct = prime direct. No other early acts changed.",
        target="Independent screen read stage 1, all four policies valid. Each side is independently eligible and retained. Include all screened regardless of replay trigger.",
        primary="Wait minus mean of read and duplicate, final wins including shared PPO tiebreak. 16384 paired layout bootstrap within domain. Require positive lower 95% bound. Direct is secondary. Report both single controls, early score and invalid sensitivity.")
class Trial(MindGames):
    def control(self,t,car,k,sums):
        if t!=T:return super().control(t,car,k,sums)
        self.start=self.telemetry()
        previous=self.state.clone()
        act,wing=super().control(t,car,k,sums)
        self.proposal=self.state[self.player,0].long().clone()
        self.eligible=self.proposal==1
        if self.screen:return act,wing
        active=self.eligible&((self.arm==1)|(self.arm==3))
        choice=torch.full_like(self.code,-1)
        choice[self.player]=torch.where(active,(self.arm==3).int(),-1)
        prime(torch,choice,t*.15,car,k,self.teams,previous)
        a,b=step(torch,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,previous)
        apply=choice>=0
        self.state.copy_(torch.where(apply[:,None],previous,self.state))
        return torch.where(apply,a,act),torch.where(apply,b,wing)

def tensors(d):return {k:v.detach().cpu().tolist() for k,v in d.items()}

@torch.no_grad()
def run(tag,task):
    from strategy_v2.opening_revision import verify
    verify(LOCK,protocol())
    seed,dr=BOARD[tag]
    dst=DST/tag
    dst.mkdir(exist_ok=True)
    target=dst/(task+".json")
    if target.exists():raise FileExistsError(target)
    full=2*N*len(RIVALS)
    args=Namespace(name=tag,seed=seed,layouts=N,dr=dr)
    screen=task=="screen"
    if screen:
        pairs=[("read",r) for r in RIVALS]
        m=full
        ix=np.arange(full)
    else:
        source=read(dst/"screen.json")
        assert source["plan"]==digest(LOCK)
        idx=np.flatnonzero((np.array(source["proposal"])==1).reshape(-1,2).any(1))
        ix=np.stack([idx*2,2*idx+1],1).flatten()
        pairs=[("read",RIVALS[i//N]) for i in idx]*4
        rng=np.random.default_rng(seed+515)
        assignment=np.stack([rng.permutation(4) for i in ix]).T.copy()
        np.testing.assert_array_equal(np.sort(assignment,0),np.broadcast_to(np.arange(4)[:,None],assignment.shape))
        args.layouts=1
        m=len(ix)*4
        goldfile=DST/(tag+"_gold")/"ppo.json"
        gm=read(goldfile.with_name("manifest.json"))
        for k,v in dict(first_seed=seed,layouts=N,opponents=list(RIVALS),golden=True,dr=dr,models=["ppo"]).items():
            assert gm[k]==v,k
        for k,h in gm["sha256"].items():assert digest(ROOT.parent/k)==h
        goldraw=read(goldfile)
        gold={k:np.tile(np.array(goldraw[k])[ix],4).tolist() for k in ("winner","valid")}
    info=config(args,pairs)
    info.update(requested=N,plan=digest(LOCK),scenario=ix.tolist())
    g=Trial(m,shared_localization=True)
    g.screen=screen
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        if not screen:
            # prepare() assigns the controllers and sides. Replace only the
            # layouts before any tick and verify the exact screened state.
            seeds=np.tile(seed+ix//2%N,4)
            g.arena.reset(seeds.tolist(),golden=False,lidar_opponent=True,
                dr_config=DomainRandomizationConfig() if dr else None,dr_seed=3843)
            g.arm=torch.tensor(assignment.flatten(),device="cuda")
            info.update(gold=digest(goldfile),screen=digest(dst/"screen.json"),assignment=assignment.tolist())
        data={k:wp.to_torch(getattr(g.arena,k)).clone() for k in ("q0","dr_params","dr_delay","_colors","_values")}
        if not screen:
            init=torch.load(dst/"initial.pt",weights_only=True,map_location="cuda")
            assert source["initial"]==digest(dst/"initial.pt")
            for k,v in data.items():assert torch.equal(v,init[k][np.tile(ix,4)]),k
        else:
            torch.save({k:v.cpu() for k,v in data.items()},dst/"initial.pt")
            info["initial"]=digest(dst/"initial.pt")
        assert (g.code[g.player]==4).all()
        start=monotonic()
        for t in range(T+1 if screen else g.arena.max_control_steps):
            if t==T:assert not g.state[g.player,10].any()
            g.tick(t)
            if t==T:info.update(tensors(dict(proposal=g.proposal,executed=g.state[g.player,0],side=g.side)))
            if t==T+31:info.update(tensors(dict(margin48=g.telemetry()[:,2:4])))
            if t%200==199:
                torch.cuda.synchronize()
                print(tag,m,t+1,round(monotonic()-start,1),flush=True)
        if not screen:info.update(tensors(g.result(gold)))
        info["seconds"]=monotonic()-start
        save(target,info)
        print(tag,task,m,int(g.eligible.sum()),info["seconds"],flush=True)

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("freeze","screen","run"))
    p.add_argument("tag",choices=BOARD,nargs="?")
    a=p.parse_args()
    if a.mode=="freeze":
        DST.mkdir(exist_ok=True)
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,protocol())
        print("locked",digest(LOCK))
    else:run(a.tag,a.mode)
