"""Pre-specified diagnostic release experiment, on untouched boards only.
Subgroup discovered in endplan trees, using the old step() 'down' threshold.
"""
from argparse import Namespace,ArgumentParser
from time import monotonic
from pathlib import Path
import numpy as np
import torch,warp as wp
from strategy_v2.end_collect import OUT,ROOT,RIVALS,config,Tree,tiebreak,digest,read,save,TIMES,sources
from strategy_v2.opening_trial import tensors
from strategy_v2.end_trigger import need_release

DATA={"release":(17400000,False,80),"release_dr":(17410000,True,80)}
PLAN=OUT/"release_plan.json"
LABELS=("read","probe","direct","repeat")
def design():
    return dict(sets={k:list(v) for k,v in DATA.items()},arms=list(LABELS),opponents=list(RIVALS),
        files={k:digest(ROOT/k) for k in ("end_release.py","end_trigger.py","feint_plan.py","mind_features.py")},
        sim=sources(),discovery=digest(OUT/"audit.json"),trigger="At 102s, before deciding, state stage 8, current local predicted lead minus behind below -0.14, rival fresh.",
        primary="Only triggered, four valid. Probe vs mean of read and duplicate, final wins including same PPO tiebreak, paired board bootstrap within domain 16384 draws. Require lower two-sided 95% bound >0, report adverse missing bound and contact alerts.",
        secondary="Direct vs same baseline and probe vs direct, arm-specific reactions after 3s, nontriggered same-action control, realized full rollouts, estimate switching only triggered cases. No interaction at 111 seconds. All branches resume read immediately after priming.",
        discovery_note="Subgroup discovered by inspecting training, validation and held-out endplan trees including their outcomes. Those boards excluded from this trial.")
class Gates(Tree):
    def control(self,t,car,k,sums):
        if t==TIMES[0]:
            self.base=self.telemetry()
            self.stage0=self.state[self.player,0].clone()
            self.lead=(self.now[:,2]-self.now[:,3])[self.player]
            self.gate_fresh=(k[self.player,0]>=0.)&(k[self.player,4]>=0.)&(k[self.player,4]<.45)
            self.eligible=need_release(self.state[self.player],self.now[self.player],k[self.player])
            self.first=torch.where(self.eligible&(self.arm!=3),self.arm,0)
            self.second=torch.zeros_like(self.first)
        return super().control(t,car,k,sums)

@torch.no_grad()
def run(tag):
    assert read(PLAN)==design()
    seed,dr,n=DATA[tag]
    folder=OUT/tag
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"games.json").exists():raise FileExistsError(tag)
    args=Namespace(name=tag,layouts=n,seed=seed,dr=dr)
    pairs=[("read",r) for r in RIVALS]
    count=2*len(pairs)*n
    gold,h=tiebreak(tag,seed,dr,n)
    meta=config(args,pairs)
    allocation=np.argsort(np.random.default_rng(seed+319).random((4,count)),0)
    meta.update(gold=h,plan=digest(PLAN),allocation=allocation.tolist())
    A=TIMES[0]
    start=monotonic()
    g=Gates(count,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        for j in range(A):
            g.tick(j)
            if j in (249,499):print(tag,j,round(monotonic()-start,2),flush=True)
        snap=g.snapshot()
        records=[];diag=[]
        for i in range(4):
            g.rewind(A,snap)
            g.arm=torch.as_tensor(allocation[i],device=g.device)
            sequence=[];tele=[];requests=[]
            for t in range(A,g.arena.max_control_steps):
                g.tick(t)
                if t==A:
                    first=g.option.clone()
                    root=g.mark
                    before=g.inputs.clone()
                    if i:
                        assert meta["initial"]==root and torch.equal(diag[0]["x"],before)
                        assert torch.equal(diag[0]["eligible"],g.eligible)
                        assert torch.equal(diag[0]["start"],g.base)
                        assert torch.equal(diag[0]["command"],g.rivals_cmd())
                    else:meta["initial"]=root
                    rc=g.rivals_cmd().clone()
                if t<A+20 and t>=A+14:requests.append(g.rivals_cmd())
                sequence.append(g.state[g.player,0].to(torch.int8))
                if t+1-A in (20,40,60,90,120):tele.append(g.telemetry())
            result=g.result(gold)
            record=tensors({k:result[k] for k in ("points","regular","health","score","risk")})
            records.append(record)
            diag.append(dict(x=before,eligible=g.eligible,option=first,chosen=g.first,stage=g.stage0,lead=g.lead,
                    fresh=g.gate_fresh,start=g.base,command=rc,after=torch.stack(tele,1),motion=torch.stack(requests).mean(0),
                    sequence=torch.stack(sequence,1)))
            print(tag,"pass",i,int(g.eligible.sum()),round(monotonic()-start,2),flush=True)
        np.savez_compressed(folder/"events.npz",**{k:torch.stack([v[k] for v in diag]).cpu().numpy() for k in diag[0]})
        meta.update(records=records,sha=digest(folder/"events.npz"),seconds=monotonic()-start)
        save(folder/"games.json",meta)
if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("tag",choices=["freeze",*DATA])
    a=p.parse_args()
    if a.tag=="freeze":
        if PLAN.exists():raise FileExistsError(PLAN)
        save(PLAN,design())
    else:run(a.tag)
