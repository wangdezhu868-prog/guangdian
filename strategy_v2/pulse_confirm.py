"""Post-selection replication on new randomized layouts. Online ExtraTrees + live guard gate."""
import sys,time
from argparse import Namespace
import numpy as np
import torch,warp as wp
from strategy_v2 import pulse_arena as base
from strategy_v2.pulse_data import OUT,MODEL,ROOT,read,digest,save
from strategy_v2.pulse_forest import predict,load
from strategy_v2.watch_alt import gate
from strategy_v2.watch_metric import estimate
from strategy_v2.watch_rule import row

HOME=OUT/"confirm"
SEED=21130000
N=160
LOCK=HOME/"plan.json"
ARMS=["hold","old","tree","tree_replay"]
COUNT=N*2*len(base.RIVALS)
def design():
    assert base.plan()==read(base.LOCK)
    boards=read(MODEL/"main.json")["boards"]
    assert not set(range(SEED,SEED+N))&set(boards)
    return dict(parent=digest(base.LOCK),source=digest(ROOT/"pulse_confirm.py"),
         motivation=digest(OUT/"report.json"),weights=digest(MODEL/"extra.npz"),
         arms=ARMS,seed=SEED,dr=True,layouts=N,opponents=list(base.RIVALS),total=COUNT,
         rule="One 102 s intervention from 171 local rows and fresh own guard state. Tree uses sign of max predicted regular advantage, old uses prior -.14 rule, then feedback and velocity sampling. No tuning.",
         primary="Tree vs old, complete pairs across four branches + matched gold. Stratified 16384 board bootstrap, lower 95% win > 0 and no increase in games with additional warning since 102 s.",
         secondary="Repeat tree vs old, hold vs tree, replay drift, per role, regulation and alerts. Include invalid sensitivity. No winner selection on outcomes.")
class Confirm(base.Run):
    def control(self,t,car,k,sums):
        if t==base.B:
            x=self.tape
            x[:,-1]=row(torch,self.hist,self.ctx[self.player])
            ready=base.fresh(k[self.player])&(self.state[self.player,0]==8)
            old=ready&((self.now[self.player,2]-self.now[self.player,3])<-.14)
            prediction=predict(x.cpu().numpy(),self.forest)[:,:2]
            z=torch.from_numpy(prediction).to(self.device)
            tree=torch.where(ready&(z.max(1).values>0.),z.argmax(1)+1,0)
            self.decision=torch.stack((tree,old.long()),1)
            self.values=z
            self.assignment=self.offer
            self.offer=torch.where(self.assignment==0,0,torch.where(self.assignment==1,old.long(),tree))
        return super().control(t,car,k,sums)

@torch.no_grad()
def collect():
    path=HOME/"data.npz"
    if path.exists():raise FileExistsError(path)
    base.setup()
    pairs=[("read",r) for r in base.RIVALS]
    args=Namespace(name="confirm",seed=SEED,layouts=N,dr=True)
    m=base.config(args,pairs)
    m.update(plan=digest(LOCK))
    save(HOME/"design.json",m)
    a=base.order(SEED,COUNT,4)
    g=Confirm(COUNT,shared_localization=True)
    g.forest=load()
    t0=time.monotonic()
    def log(*x):print(*x,round(time.monotonic()-t0,2),flush=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        base.check_model(g.arena.model)
        g.tape=torch.zeros((g.n,171,58),device=g.device)
        g.released=torch.zeros_like(g.idx,dtype=torch.bool)
        g.records+=("tape","released")
        g.offer=torch.zeros_like(g.idx)
        for t in range(base.B):
            g.tick(t)
            if t in (219,449,679):log("prefix",t)
        assert not g.released.any()
        snap=g.snapshot()
        branches=[]
        for i in range(4):
            g.rewind(base.B,snap)
            d,sig=g.segment(base.B,g.arena.max_control_steps,a[i])
            if not i:
                initial=sig
                top=dict(x=g.tape.clone(),decisions=g.decision,values=g.values,
                    board=SEED+g.idx//2%N,role=g.idx//(2*N),side=g.side)
            else:
                assert sig==initial
                assert torch.equal(g.decision,top["decisions"]) and torch.equal(g.values,top["values"])
            d["policy"]=g.assignment
            branches.append(d)
            log("leaf",i,int((d["points"]>=0).sum()))
        rank=torch.as_tensor(a.argsort(0).T.copy(),device=g.device)
        data={k:v.cpu().numpy() for k,v in top.items()}
        for k in branches[0]:
            z=torch.stack([r[k] for r in branches],1)[g.idx[:,None],rank]
            data[k]=z.cpu().numpy()
    assert (data["policy"]==np.arange(4)).all()
    assert np.array_equal(data["act"][:,2:],np.repeat(data["decisions"][:,:1],2,axis=1))
    assert (data["act"][:,1]==data["decisions"][:,1]).all()
    np.savez_compressed(path,**data,allocation=a)
    m.update(sha=digest(path),seconds=time.monotonic()-t0,signature=initial)
    save(HOME/"manifest.json",m)
    log("complete")

if __name__=="__main__":
    HOME.mkdir(exist_ok=True)
    name=sys.argv[1]
    if name=="freeze":
        if LOCK.exists():raise FileExistsError()
        save(LOCK,design())
    else:
        assert read(LOCK)==design()
        if name=="gold":
            base.SETS["confirm"]=(SEED,True,N)
            base.OUT=HOME
            base.LOCK=LOCK
            base.gold("confirm")
        elif name=="collect":collect()
        else:raise ValueError()
