"""Simultaneous read controllers on BOTH sides. Single shared GPU runner. No actuator connection."""
from argparse import Namespace
from pathlib import Path
import time,sys
import numpy as np
import torch,warp as wp
from strategy_v2.reply294_trial import ROOT,MODEL,OUT,LOCK,save,read,digest
from strategy_v2.reply294_policy import Planner,recommendations,IN
from strategy_v2.reserve_inputs import features
from strategy_v2.reserve_data import release,load,predict
from strategy_v2.reserve_protocol import MODEL as OLD
from strategy_v2.mind_arena import MindGames
from strategy_v2.feint_arena import flat
from strategy_v2.feint_plan import step
from strategy_v2.end_actions import intervene
from strategy_v2.lanes_motion import steer,fresh
from strategy_v2.reserve_arena import row,qmm
from strategy_v2.watch_collect import setup,check_model,fingerprint,config,order
from strategy_v2.mini_geometry import install
BASE=34100000
COUNT=768
CODES=("whole","reply","network")
PAIRS=((1,0),(0,0),(1,1),(2,0),(0,0))
PATH=OUT/"duel"
PLAN=PATH/"plan.json"

def design():
    assert digest(LOCK)==read(OUT/"comparison.json")["protocol"]
    assert not set(range(BASE,BASE+COUNT))&set(read(MODEL/"data.json")["boards"])
    return dict(setup=setup(),controller=digest(OUT/"comparison.json"),base=BASE,n=COUNT,dr=True,
      codes=list(CODES),pairs=[list(p) for p in PAIRS],
      primary="Direct regulation reply vs whole, scoring W=1,D=.5,L=0. One shuffled 5-way branch per matchup. Both colours every board. 95% paired interval by layout, not per colour or suffix. Secondary paired change from whole vs whole and replay drift. Only complete healthy layouts in direct comparisons.",
      code={k:digest(ROOT/k) for k in ("reply294_duel.py","reply294_policy.py","reserve_inputs.py","mind_arena.py","feint_arena.py","exit_rollout.py","feint_plan.py","end_actions.py","lanes_motion.py")},
      models={str(k.relative_to(ROOT)):digest(k) for k in (MODEL/"full.onnx",OLD/"back_greedy.npz",OLD/"back_late.npz",ROOT/"results/flow/model.pt")})

class Both(MindGames):
    def ready(self):
        # MindGames.handle reads hist from self.player. Extend it to both actual vehicle slots.
        self.player=torch.arange(2*self.n,device=self.device)
        self.hist=self.hist.repeat_interleave(2,dim=0)
        assert (self.code==4).all()
        self.tape=torch.zeros((2*self.n,171,58),device=self.device)
        self.released=torch.zeros((2*self.n,),device=self.device,dtype=torch.bool)
        self.window=torch.zeros((2*self.n,11,58),device=self.device)
        self.records+=("released","window")
        self.actor=Planner(MODEL,OLD,False)
        self.selector=load()
        self.side_idx=self.teams.cpu().numpy()
        self.current=None
        self.moves={}
        self.inputs_at={}
    def plan(self,t,car,k):
        late=t==740
        ok=fresh(k).cpu().numpy()
        prev=self.moves[700] if late else np.zeros_like(self.start_act)
        x,p,h=features(self.window.cpu().numpy(),flat(self.belief.tracks).cpu().numpy(),self.side_idx,
            self.state[:,0].cpu().numpy(),self.start_act,prev,late)
        past=self.middle if late else self.tape[:,-11:].cpu().numpy()
        sig=fingerprint([self.window,self.state,self.h,self.hist,self.prev_cmd,car,k,flat(self.belief.tracks),wp.to_torch(self.arena.data.qpos),wp.to_torch(self.arena.data.qvel)])
        if not late and self.current is not None:
            assert self.current[0]==sig
            proposals=self.current[1]
        else:
            query=dict(x=x,p=p,h=h,past=past)
            if not late:self.middle=self.window.cpu().numpy().copy()
            from strategy_v2.reply294_policy import matrix,utility
            z,q=self.actor.batch(query,late)
            q["network"]=matrix(utility(z,"gain"),late)
            proposals=np.stack([recommendations(q[code],ok,late)[0] for code in CODES],1)
            if not late:self.current=(sig,proposals)
        self.inputs_at[t]=(sig,ok,proposals)
        choice=proposals[np.arange(2*self.n),self.methods]
        assert not choice[~ok].any()
        self.moves[t]=choice
        return choice

    def control(self,t,car,k,sums):
        if t<=680 and t%4==0:self.tape[:,t//4]=row(torch,self.hist,self.ctx)
        if 680<=t<=740 and t%2==0:
            self.window.copy_(torch.roll(self.window,-1,1))
            self.window[:,-1]=row(torch,self.hist,self.ctx)
        if t==680:
            tape=self.tape.cpu().numpy()
            ok=fresh(k).cpu().numpy()
            act=release(tape,self.state[:,0].cpu().numpy(),ok,predict(tape,self.selector)[:,:2])
            self.start_act=act.copy()
        elif t in (700,740):act=self.plan(t,car,k)
        else:return step(torch,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)
        code=torch.as_tensor(act,device=self.device,dtype=torch.int32)
        self.released.logical_or_(code>0)
        m,f,_=intervene(torch,int(t!=680),code,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)
        return m,f

    def handle(self,cars,kin,ticks,active,mask,chosen,switch,cmd):
        result=super().handle(cars,kin,ticks,active,mask,chosen,switch,cmd)
        if self.t>=680:
            request=wp.to_torch(result).view(-1,2)
            me,other=flat(cars)[:,:2],flat(kin)[:,:5]
            alt,ids=steer(torch,me,other,request)
            applied=torch.where(self.released[:,None],alt,request)
            request.copy_(applied)
            self.prev_cmd.copy_(applied)
            self.adjust=torch.where(self.released,ids,0).byte()
        return result

@torch.no_grad()
def run(dry=False):
    assert read(PLAN)==design()
    name="smoke" if dry else "match"
    count=3 if dry else COUNT
    seed=BASE-2000 if dry else BASE
    out=PATH/(name+".npz")
    if out.exists():raise FileExistsError(out)
    args=Namespace(seed=seed,layouts=count,dr=True,name=name)
    n=2*count
    meta=config(args,[("read","read")])
    meta.update(primary=read(PLAN)["primary"],order="board then candidate side; score, warnings and controls in red/white order; points in candidate order",controllers=list(CODES),models=["br2","flow","forest","whole","full"])
    arena=Both(n,shared_localization=True)
    t0=time.monotonic()
    def log(*v):print(name,*v,round(time.monotonic()-t0,3),flush=True)
    perm=order(seed+81,n,len(PAIRS))
    records=[];rows=np.arange(n)
    def value(x):return x.detach().cpu().numpy().copy()
    def pair(x):return x.reshape(n,2,*x.shape[1:])
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(arena.dev))):
        arena.init(args,[("read","read")],external=False)
        arena.ready()
        a=arena.arena
        check_model(a.model)
        init=value(qmm(arena))
        for t in range(700):
            if t==680:base_alert=value(wp.to_torch(arena.arena.foul_counts))
            arena.tick(t)
            if t in (239,469,699):log("prefix",t)
        before=arena.snapshot()
        side=value(arena.side)
        assert np.array_equal(side,rows%2)
        prefix=dict(initial=init,side=side,board=seed+rows//2,first=pair(arena.start_act),
            dr=value(wp.to_torch(a.dr_params)),delay=value(wp.to_torch(a.dr_delay)),color=value(wp.to_torch(a._colors)),
            value=value(wp.to_torch(a._values)),mm=value(qmm(arena)),base_alert=base_alert,alert105=value(wp.to_torch(a.foul_counts)),allocation=perm)
        for k in ("initial","dr","delay","color","value"):
            assert np.array_equal(prefix[k][::2],prefix[k][1::2]),k
        for i,arm in enumerate(perm):
            arena.rewind(700,before)
            modes=np.asarray(PAIRS)[arm].copy()
            modes[side==1]=modes[side==1,::-1]
            arena.methods=modes.reshape(-1)
            path=[];motion=[];trace=[]
            for t in range(700,800):
                arena.tick(t)
                if (t+1)%4==0:path.append(qmm(arena))
                motion.append(arena.adjust)
                trace.append(arena.prev_cmd.clone())
            result=arena.result()
            rec=dict(scenario=arm,modes=modes,mid=pair(arena.moves[700]),late=pair(arena.moves[740]),
                 pos=value(torch.stack(path,1)),adjust=pair(value(torch.stack(motion,1))),
                 cmd=pair(value(torch.stack(trace,1))),score=value(wp.to_torch(a.score)),warnings=value(wp.to_torch(a.foul_counts)),
                 final=value(wp.to_torch(a.settled_q)),points=value(result["points"]),health=value(result["health"]),
                 winner=value(result["regular"]),settled=value(wp.to_torch(a.stats)[:,2]))
            for tag,t in (("mid",700),("late",740)):
                _,ok,proposals=arena.inputs_at[t]
                rec[tag+"_ok"]=pair(ok);rec[tag+"_actions"]=pair(proposals)
            records.append(rec)
            log("pass",i,int((rec["points"]>=0).sum()))
    rank=np.argsort(perm.T,axis=1)
    data={k:np.stack([r[k] for r in records],axis=1)[rows[:,None],rank] for k in records[0]}
    np.savez_compressed(out,**prefix,**data)
    save(out.with_suffix(".json"),dict(sha=digest(out),plan=digest(PLAN),meta=meta,seed=seed,n=count,fork=arena.current[0],seconds=time.monotonic()-t0))
    log("saved")
if __name__=="__main__":
    task=sys.argv[1]
    if task=="lock":
        PATH.mkdir(exist_ok=True)
        if PLAN.exists():raise FileExistsError(PLAN)
        save(PLAN,design());print(digest(PLAN))
    elif task in ("run","smoke"):run(task=="smoke")
    else:raise ValueError(task)
