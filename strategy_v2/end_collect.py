"""Exhaustive two-level endgame trees from exact same-tick snapshots."""
from argparse import Namespace,ArgumentParser
from pathlib import Path
from time import monotonic
import torch
import warp as wp
import numpy as np
from strategy_v2.fork20 import fingerprint
from strategy_v2.opening_trial import ROOT,RIVALS,read,check,save,digest,config
from strategy_v2.mind_arena import MindGames
from strategy_v2.end_actions import intervene,vector,TIMES,OPTIONS

OUT=ROOT/"results"/"endplan"
DOMAINS={"train":(17200000,False,80),"random":(17210000,True,80),"small":(17197000,True,1)}

def sources():
    check()
    return {k:digest(ROOT/k) for k in ("end_actions.py","end_collect.py","mind_arena.py","exit_rollout.py","arena_v2.py")}

def tiebreak(tag,seed,dr,n):
    p=OUT/(tag+"_gold")/"ppo.json"
    m=read(p.with_name("manifest.json"))
    for k,v in dict(first_seed=seed,layouts=n,opponents=list(RIVALS),golden=True,dr=dr,models=["ppo"],gold_offset=800000,shared_localization=True).items():
        assert m[k]==v,k
    for k,h in m["sha256"].items():assert digest(ROOT.parent/k)==h,k
    return read(p),digest(p)

class Tree(MindGames):
    def control(self,t,car,k,sums):
        if t not in TIMES:return super().control(t,car,k,sums)
        j=TIMES.index(t)
        first=self.first if j else torch.zeros_like(self.idx)-1
        x=vector(torch,self.hist,self.ctx[self.player],self.state[self.player],first)
        assert torch.isfinite(x).all()
        self.inputs=x
        self.mark=fingerprint([x,car,k,sums,self.state,self.h,self.now,self.future,
            wp.to_torch(self.arena.data.qpos),wp.to_torch(self.arena.data.qvel)]+[h for _,_,h in self.nets])
        act=torch.zeros_like(self.code)
        act[self.player]=(self.second if j else self.first).int()
        m,f,choice=intervene(torch,j,act,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)
        self.option=choice[self.player].clone()
        return m,f

@torch.no_grad()
def collect(tag):
    seed,dr,n=DOMAINS[tag]
    smoke=tag=="small"
    path=OUT/tag
    path.mkdir(parents=True,exist_ok=True)
    if (path/"tree.pt").exists():raise FileExistsError(path)
    pairs=[("read",r) for r in RIVALS]
    count=len(pairs)*2*n
    args=Namespace(name=tag,layouts=n,seed=seed,dr=dr)
    meta=config(args,pairs)
    meta.update(files=sources(),options=OPTIONS,times=TIMES,split="layout % 10: 0-6 train, 7 validation, 8-9 holdout")
    if smoke:
        gold=dict(valid=[True]*count,winner=[-1]*count)
    else:gold,meta["gold"]=tiebreak(tag,seed,dr,n)
    save(path/"design.json",meta)
    g=Tree(count,shared_localization=True)
    trial=np.random.default_rng(seed+330)
    start=monotonic()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        A,B=TIMES
        if smoke:A0=A-4
        else:A0=0
        for t in range(A0,A):
            g.tick(t)
            if t in (249,499):print(tag,t,round(monotonic()-start,1),flush=True)
        def order():
            return torch.as_tensor(np.argsort(trial.random((3,count)),axis=0),device=g.device)
        def play(a,b):
            cmd=[]
            for j in range(a,b):
                g.tick(j)
                if j==a:
                    mark=g.mark
                    mark2=fingerprint([g.rivals_cmd()])
                if 14<=j-a<20:cmd.append(g.rivals_cmd())
            return mark,mark2,g.inputs,g.option,torch.stack(cmd).mean(0)
        # Smoke starts at tick 676 to exercise the same branch logic more quickly.
        snap=g.snapshot()
        first=order()
        candidates=[]
        marks=[]
        for i in range(3):
            g.rewind(A if not smoke else 4,snap)
            if smoke:g.arena._controls=A;g.arena._observed=A-1
            g.first=first[i]
            u,v,x,o,d=play(A,B)
            if i==0:root=(u,v)
            assert root==(u,v)
            sub=g.snapshot()
            second=order()
            leaves=[]
            for k in range(3):
                g.rewind(B,sub)
                g.second=second[k]
                r,s,y,p,e=play(B,g.arena.max_control_steps)
                if k==0:edge=(r,s)
                assert edge==(r,s)
                result=g.result(gold)
                leaves.append(dict(a=g.first,b=g.second,x=x,y=y,oa=o,ob=p,rival_a=d,rival_b=e,
                    **{name:result[name].clone() for name in ("points","score","health","regular","risk")}))
            marks.append(edge)
            candidates.extend(leaves)
            del sub
            print(tag,"first branch",i,round(monotonic()-start,2),flush=True)
        def stack(k):return torch.stack([d[k] for d in candidates],1)
        slot=stack("a")*3+stack("b")
        assert torch.equal(slot.sort(1).values,torch.arange(9,device=g.device)[None].expand(count,9))
        def sorted_tensor(k):return stack(k)[g.idx[:,None],slot.argsort(1)].reshape(count,3,3,-1)
        rows={k:sorted_tensor(k) for k in candidates[0]}
        assert (rows["x"]==rows["x"][:,:1,:1]).all()
        assert (rows["y"]==rows["y"][:,:,:1]).all()
        rows["x"]=rows["x"][:,0,0];rows["y"]=rows["y"][:,:,0]
        rows["order"]=slot
        rows["board"]=seed+g.idx//2%n
        rows["side"]=g.side
        torch.save({k:v.cpu() for k,v in rows.items()},path/"tree.pt")
        meta.update(root=root,second=marks,valid=int((rows["points"]>=0).sum()),sha=digest(path/"tree.pt"),
                    seconds=monotonic()-start)
        save(path/"manifest.json",meta)
        print(tag,"valid",meta["valid"],meta["seconds"])
if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("tag",choices=DOMAINS)
    collect(p.parse_args().tag)
