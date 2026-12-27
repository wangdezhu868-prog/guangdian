"""Paired suffixes from one saved decision. Do not reconstruct eligibility from a fresh rollout."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from time import monotonic
import hashlib
import torch
import warp as wp
import numpy as np
from strategy_v2.opening_trial import ROOT, RIVALS, Trial, check, config, digest, read, save, tensors, T

OUT=ROOT/"results"/"fork20"
PLAN=OUT/"plan.json"
BOARDS={"standard":(17100000,False),"dr":(17110000,True)}
N=80
def plan():
    check()
    return dict(boards={k:list(v) for k,v in BOARDS.items()},layouts=N,rivals=list(RIVALS),tick=T,
        sources={k:digest(ROOT/k) for k in ("fork20.py","opening_trial.py","mind_arena.py","exit_rollout.py","arena_v2.py")},
        first="Balanced within board via random pass order by slot, same allocation for the two continuations except reversed choice. Snapshot before tick 134, no rerolled prefixes.",
        primary="First read draw (proposal==1), valid in both branches. Final wins wait minus read, shared PPO tiebreak. Layout bootstrap within domain x 16384, positive lower 95% bound required, report invalid bounds.",
        secondary="4.8 s score margin, regulation, contact alerts, same-decision negative controls. No peeking at later state to select subjects.")
def fingerprint(tensors_):
    h=hashlib.sha256()
    for a in tensors_:h.update(a.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def allocation(seed,n):
    # Equal number of first-pass wait assignments among 16 slots on each layout.
    rng=np.random.default_rng(seed+4321)
    return np.stack([rng.permutation(np.arange(len(RIVALS)*2)%2) for _ in range(n)]).reshape(n,-1,2).transpose(1,0,2).flatten()
class Fork(Trial):
    def control(self,t,car,k,sums):
        if t==T:
            self.input_hash=fingerprint([car,k,sums,self.hist,self.h,self.state,self.ctx,self.now,self.future,
               self.telemetry(),wp.to_torch(self.arena.data.qpos),wp.to_torch(self.arena.data.qvel)]+[h for _,_,h in self.nets])
        return super().control(t,car,k,sums)
@torch.no_grad()
def run(tag):
    assert read(PLAN)==plan()
    dst=OUT/(tag+".json")
    if dst.exists():raise FileExistsError(dst)
    seed,dr=BOARDS[tag]
    args=Namespace(name=tag,seed=seed,dr=dr,layouts=N)
    pairs=[("read",r) for r in RIVALS]
    m=len(pairs)*N*2
    goldfile=OUT/(tag+"_gold")/"ppo.json"
    gm=read(goldfile.with_name("manifest.json"))
    for k,v in dict(first_seed=seed,layouts=N,opponents=list(RIVALS),golden=True,dr=dr,models=["ppo"],gold_offset=800000,shared_localization=True).items():
        assert gm[k]==v,k
    for k,h in gm["sha256"].items():assert digest(ROOT.parent/k)==h,k
    gold=read(goldfile)
    info=config(args,pairs)
    order=allocation(seed,N)
    info.update(plan=digest(PLAN),gold=digest(goldfile),order=order.tolist(),passes=[])
    g=Fork(m,shared_localization=True)
    g.screen=False
    start=monotonic()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        assert (g.code[g.player]==4).all()
        for j in range(T):g.tick(j)
        assert not g.state[g.player,10].any()
        snapshot=g.snapshot()
        for i in (0,1):
            g.rewind(T,snapshot)
            g.arm=torch.tensor(order^i,device=g.device)
            g.tick(T)
            row=tensors(dict(proposal=g.proposal,executed=g.state[g.player,0],side=g.side,start=g.start))
            row.update(inputs=g.input_hash,rival=fingerprint([g.rivals_cmd()]))
            if i:
                for k in ("proposal","side","start","inputs","rival"):
                    assert info["passes"][0][k]==row[k],k
            print(tag,i,"trigger",int(g.eligible.sum()),row["inputs"],flush=True)
            for j in range(T+1,g.arena.max_control_steps):
                g.tick(j)
                if j==T+31:row.update(tensors(dict(margin48=g.telemetry()[:,2:4])))
                if j%300==299:
                    torch.cuda.synchronize()
                    print(tag,i,j+1,round(monotonic()-start,1),flush=True)
            row.update(tensors(g.result(gold)))
            info["passes"].append(row)
        info["seconds"]=monotonic()-start
        save(dst,info)
        print(tag,"done",info["seconds"],flush=True)
if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stage",choices=["freeze",*BOARDS])
    a=p.parse_args()
    if a.stage=="freeze":
        OUT.mkdir(parents=True,exist_ok=True)
        if PLAN.exists():raise FileExistsError(PLAN)
        save(PLAN,plan())
    else:run(a.stage)
