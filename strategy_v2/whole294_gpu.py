"""Predeclared 102/105/111 s match against unmodified read. No model is fit on this experiment."""
from argparse import Namespace
import sys,time
import torch,warp as wp
import numpy as np
from strategy_v2 import confirm294 as last
from strategy_v2.reserve_protocol import ROOT,MODEL,ROSTER,digest,save,read,base
from strategy_v2.reserve_arena import Reserve,A,B,C,END,qmm,load,predict,release,row,order
from strategy_v2.feint_arena import flat
OUT=ROOT/"results/whole294"
LOCK=OUT/"protocol.json"
SETS={"standard":(25200000,False,96),"random":(25210000,True,96)}
def protocol():
    assert last.protocol()==read(last.LOCK)
    assert read(last.OUT/"report.json")["protocol"]==digest(last.LOCK)
    assert read(last.OUT/"report.json")["pass"]
    used=set()
    for s,_,n in list(last.SETS.values())+list(last.old.SETS.values()):used.update(range(s,s+n))
    for s,_,n in SETS.values():
        assert not used&set(range(s,s+n));used.update(range(s,s+n))
    return dict(sets={k:list(v) for k,v in SETS.items()},roles=ROSTER,setup=base.setup(),previous=digest(last.LOCK),
      confirmation=digest(last.OUT/"report.json"),source=digest(ROOT/"whole294_gpu.py"),
      inherited={k:digest(ROOT/k) for k in ("confirm294_eval.py","reserve_metrics.py","reserve_data.py","reserve_backward.py","reserve_inputs.py","reserve_arena.py","pulse_arena.py","watch_metric.py","feint_plan.py","end_actions.py","lanes_motion.py","exit_rollout.py","reserve_back_live.py","reserve_live.py")},
      primary="Full match from reset. Same original read for 0..102 s, then frozen selective at 102 and two greedy ExtraTrees decisions at 105,111 compared to original read throughout. No retraining. Fresh position and advantage >.025 for each tree switch. Seven-velocity guard after release. Read never enables it.",
      score="8 external roles x 2 sides; joint primary uses only paired chosen valid trajectories in both physical domains. Use shared PPO gold on regulation draw. Gold unresolved no win. Lower endpoint of 95% paired 16384 board-stratified bootstrap for win delta >0 and net number of games with new warning since 102 <=0. Same action sequence shares exact trajectory.",
      extra="Secondary controls selective only, greedy without opening, last only, repeat and four family opponents in regulation. No extra credit for multiple wins on one board. Report domains, sides, regular margin and full alert totals separately.",
      routing="Two roots. S=frozen selective. X=unchanged when S releases; otherwise randomized probe or direct only if freshly guarding, else unchanged. Use S for read if S stayed. Random order per row. Each root forks 3 at 105, 3 at 111 under each and one 111 repeat of fully continued suffix. Never use X-only forced departures or future data as a main feature.")
def allocate(seed,n):
    return base.order(seed+14,n,2),1+base.order(seed+57,n,2)[0]

class Whole(Reserve):
    def control(self,t,car,k,sums):
        if t!=A:return super().control(t,car,k,sums)
        i=self.player
        r=row(torch,self.hist,self.ctx[i])
        self.window.copy_(torch.roll(self.window,-1,1))
        self.window[:,-1]=r
        self.tape[:,-1]=r
        tape=self.tape.cpu().numpy()
        delta=predict(tape,self.forest)[:,:2]
        ok=base.fresh(k[i]).cpu().numpy()
        stage=self.state[i,0].cpu().numpy()
        sel=release(tape,stage,ok,delta)
        alt=np.where((sel==0)&(stage==8)&ok,self.other,0)
        self.offer=torch.as_tensor(np.where(self.root==0,sel,alt),device=self.device)
        self.gain=delta
        return base.Run.control(self,t,car,k,sums)

def children(g,seed,trace):
    n=g.n
    a,b=order(seed,n)
    first,entry=g.part(A,B)
    snap=g.snapshot()
    record=dict(tape=g.tape.cpu().numpy().copy(),delta=g.gain,
                **{"first_"+k:v.cpu().numpy() for k,v in first.items()})
    trace("entered",int((g.offer>0).sum()))
    marks=[];roots=[];leaves=[]
    for t in range(3):
        g.rewind(B,snap)
        mid,sig=g.part(B,C,a[t])
        if not t:marks.append(sig)
        else:assert sig==marks[0]
        offer=g.branch.clone()
        roots.append(dict(**mid,index=offer))
        inner=g.snapshot()
        for j,move in enumerate(b[t]):
            g.rewind(C,inner)
            d,subsig=g.part(C,END,move)
            if not j:marks.append(subsig)
            else:assert subsig==marks[-1]
            assert not ((g.branch==3)&(offer!=0)).any()
            index=torch.where(g.branch==3,9,offer*3+g.branch)
            leaves.append(dict(**d,index=index))
            trace("leaf",t,j,int((d["points"]>=0).sum()))
        del inner
    for rows,pre in [(roots,"mid_"),(leaves,"")]:
        def stack(k):return torch.stack([z[k] for z in rows],1)
        rank=stack("index").argsort(1)
        for k in rows[0]:record[pre+k]=stack(k)[g.idx[:,None],rank].cpu().numpy()
    assert (record["index"]==np.arange(10)).all() and (record["mid_index"]==np.arange(3)).all()
    assert (record["mid_cmd"][:,:,0]==record["mid_cmd"][:,:1,0]).all()
    return record,[entry]+marks
@torch.no_grad()
def run(tag):
    seed,dr,n=SETS[tag]
    dst=OUT/tag
    dst.mkdir()
    pairs=[("read",r) for r in list(base.RIVALS)+["br2"]*4]
    count=len(pairs)*2*n
    arg=Namespace(name=tag,seed=seed,layouts=n,dr=dr)
    meta=base.config(arg,pairs)
    meta.update(plan=digest(LOCK),roles=ROSTER)
    save(dst/"design.json",meta)
    arm,extra=allocate(seed,count)
    g=Whole(count,shared_localization=True)
    g.forest=load()
    start=time.monotonic()
    def trace(*s):print(tag,*s,round(time.monotonic()-start,2),flush=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(arg,pairs,external=True)
        base.check_model(g.arena.model)
        g.before(n)
        g.offer=torch.zeros_like(g.idx)
        g.other=extra
        prefix=[qmm(g)]
        history=[];commands=[]
        for t in range(A):
            g.tick(t)
            if (t+1)%4==0:
                prefix.append(qmm(g))
                history.append(g.state[g.player,0].byte())
                commands.append(g.rivals_cmd())
            if t in (239,469,679):trace("prefix",t)
        assert not g.released.any()
        assert len(prefix)==171
        common=dict(dr=wp.to_torch(g.arena.dr_params).clone(),delay=wp.to_torch(g.arena.dr_delay).clone(),side=g.side,role=g.idx//(2*n),board=seed+(g.idx//2)%n,
           start=qmm(g),color=wp.to_torch(g.arena._colors).clone(),value=wp.to_torch(g.arena._values).clone(),
           prefix=torch.stack(prefix,1),phase=torch.stack(history,1),opponent=torch.stack(commands,1))
        init={k:v.cpu().numpy() for k,v in common.items()}
        init.update(allocation=arm,extra=extra)
        np.savez_compressed(dst/"prefix.npz",**init)
        snap=g.snapshot()
        stamps=[]
        for j in (0,1):
            g.rewind(A,snap)
            g.root=arm[j]
            leaf,marks=children(g,seed+j*733,trace)
            if j:assert marks[0]==stamps[0][0]
            stamps.append(marks)
            np.savez_compressed(dst/f"pass{j}.npz",**leaf)
            del leaf
            trace("saved",j)
    meta.update(files={k:digest(dst/k) for k in ("prefix.npz","pass0.npz","pass1.npz")},
                signatures=stamps,seconds=time.monotonic()-start)
    save(dst/"manifest.json",meta)
    trace("done")

if __name__=="__main__":
    task=sys.argv[1]
    if task=="freeze":
        OUT.mkdir(exist_ok=True)
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,protocol());print(digest(LOCK))
    else:
        assert protocol()==read(LOCK)
        act,tag=task.split("-")
        assert tag in SETS and act in ("gold","play")
        if act=="gold":
            base.SETS,base.OUT,base.LOCK=SETS,OUT,LOCK
            base.gold(tag)
        else:run(tag)
