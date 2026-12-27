"""294 mm Mini, trajectory-guided reaction and dynamic collision avoidance, new paired rollouts."""
from argparse import Namespace
import sys,time
from pathlib import Path
import numpy as np
import torch,warp as wp
from strategy_v2.watch_collect import (Watch,RIVALS,order,config,setup,check_model,TIMES,A,fingerprint)
from strategy_v2.watch_arena import Trial as Prior,open_net,plan as old_plan,choose,augment,vector
from strategy_v2.watch_rule import recommendations,row
from strategy_v2.lanes_net import OUT,MODEL,ROLES,LABELS,open_joint,ROOT,read,digest,save
from strategy_v2.lanes_motion import steer,change_flank,fresh
from strategy_v2.strategy_trials import trial,MatchRunner,ClosingSkills,protocol
ROSTER=ROLES+["chase","returner"]
SETS={"small":(19010000,True,1),"fast":(19300000,False,80),"var":(19310000,True,80)}
ARMS=["read","probe","direct","replan","window","guided","replay"]
LOCK=OUT/"plan.json"
def plan():
    return dict(arms=ARMS,roles=ROSTER,sets={k:list(v) for k,v in SETS.items()},observer=digest(MODEL/"manifest.json"),
          old=old_plan(),sim=setup(),new={k:digest(ROOT/k) for k in ("lanes_arena.py","lanes_motion.py","strategy_trials.py","watch_metric.py")},
          primary="All external complete pairs including shared gold. Compare guided vs mean of replan and identical replay. Board-cluster bootstrap (16384 stratified draws), 95% CI. Promote on positive lower win bound without increased observed alert count.",
          comparisons="Read and probe/direct at old eligibility from same matched worlds. Window without learned lane. Raw three arms for prediction. First eight external with PPO tiebreak, internal four regular only; last two unseen by new trajectory fit.",
          guidance="Original 102s swing entry and 111s response. At 102 and 103.2 choose sign by posterior path score for live flanking options. Sample seven velocities every 150ms in last 18s, including nontriggers, in both guided and window.",
          input="Rival policy, exact poses, requests, scores, contacts only used as labels. Whole boards disjoint from training; new camera and tracking noise per arena configuration.")
def gold(tag):
    seed,dr,n=SETS[tag]
    name=OUT/(tag+"_gold.json")
    if name.exists():raise FileExistsError(name)
    meta=setup()
    base=protocol()
    m=2*n*len(RIVALS)
    runner=MatchRunner(m,shared_localization=True)
    runner.skills=ClosingSkills(m)
    check_model(runner.arena.model)
    z=trial(runner,["ppo"],list(RIVALS),seed,n,True,dr)
    assert len(z["valid"])==m
    save(name,dict(info=meta,seed=seed+800000,n=n,dr=dr,rivals=list(RIVALS),sha=base["sha256"],
               plan=digest(LOCK),result=z))
    print(tag,"gold",sum(z["valid"]),m)

class Run(Prior):
    def before(self,tag):
        Prior.before(self,tag)
        self.trajectory_model=open_joint()
    def league(self,n):
        rival=(2*self.idx+1-self.side)[len(RIVALS)*2*n:]
        replacement=torch.tensor([4,5,6,7],device=self.device,dtype=self.code.dtype).repeat_interleave(2*n)
        self.code[rival]=replacement
        self.assign()

    def decide(self,t,car,k,sums):
        assert torch.equal(self.latest,row(torch,self.hist,self.ctx[self.player]))
        x=torch.cat((self.previous,self.latest[:,None]),1)
        p,b,m,y,r=self.observer(x)
        _,swing=recommendations(torch,self.flag,self.phase,self.is_fresh,x,p,b,y,r)
        self.first=torch.where(self.arm>=3,swing,self.arm)
        self.second=torch.zeros_like(self.first)
        self.enable=(self.arm==4)|(self.arm==5)
        if self.learned is None:
            self.learned=self.trajectory_model(x)
            self.root=dict(swing=swing,**dict(zip(LABELS,self.learned)))
        else:assert torch.equal(self.root["swing"],swing)
        self.wt=self.learned[1][self.idx,self.first]
        self.pred=self.learned[2][self.idx,self.first]
        self.turns=[]
        self.adjust=[]
        self.approach=[]
    def control(self,t,car,k,sums):
        i=self.player
        if t==TIMES[1]:
            inp=vector(torch,self.hist,self.ctx[i],self.state[i],self.first)
            prior=self.prior(self.hist)[0]
            adv=self.second_model(augment(inp,prior))[1]
            valid=(self.first>0)&fresh(k[i])&(self.arm>=3)
            self.second=torch.where(valid,choose(adv),0)
            self.sub=dict(in2=inp,prior2=prior,valid2=valid)
        action,wing=Watch.control(self,t,car,k,sums)
        if t in (A,A+8):
            stage=self.state[i,0]
            on=(self.arm==5)&(self.first==1)&((stage==1)|(stage==3))
            rival=k[i]
            me=car[i,:2]
            old=self.state[i,2]
            new,margin,_=change_flank(torch,me,rival,self.side,old,self.wt,self.pred,t!=A)
            choice=torch.where(on,new,old)
            self.turns.append(torch.cat((me,rival[:,:5],stage[:,None],old[:,None],choice[:,None],margin[:,None]),1))
            self.state[i,2]=choice
            wing[i]=torch.where(on,choice,wing[i]).to(wing.dtype)
        return action,wing
    def handle(self,cars,kin,ticks,active,mask,chosen,switch,cmd):
        ans=super().handle(cars,kin,ticks,active,mask,chosen,switch,cmd)
        if self.t>=A:
            ix=self.player
            xy=wp.to_torch(ans).view(-1,2)
            me=wp.to_torch(cars).flatten(0,1)[ix,:2]
            other=wp.to_torch(kin).flatten(0,1)[ix,:5]
            request=xy[ix]
            alt,idc=steer(torch,me,other,request)
            used=torch.where(self.enable,idc,0)
            applied=torch.where(self.enable[:,None],alt,request)
            xy[ix]=applied
            self.prev_cmd[ix]=applied
            self.adjust.append(used.byte())
            self.approach.append(torch.cat((me,other,request,applied),1))
        return ans

@torch.no_grad()
def collect(tag):
    seed,dr,n=SETS[tag]
    dst=OUT/tag
    dst.mkdir(exist_ok=True)
    if (dst/"data.npz").exists():raise FileExistsError(tag)
    pairs=[("read",r) for r in list(RIVALS)+["br2"]*4]
    count=2*n*len(pairs)
    args=Namespace(name=tag,seed=seed,layouts=n,dr=dr)
    meta=config(args,pairs)
    meta.update(plan=digest(LOCK),roles=ROSTER,arms=ARMS)
    save(dst/"design.json",meta)
    allocation=order(seed,count,len(ARMS))
    g=Run(count,shared_localization=True)
    start=time.monotonic()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        check_model(g.arena.model)
        g.league(n)
        g.before(tag)
        g.learned=None
        for t in range(A):
            g.tick(t)
            if t in (249,499):print(tag,"prefix",t,round(time.monotonic()-start,2),flush=True)
        g.finish_prefix()
        snap=g.snapshot()
        out=[]
        for i in range(len(ARMS)):
            g.rewind(A,snap)
            g.arm=torch.as_tensor(allocation[i],device=g.device)
            motion=[];react=[];stage=[];gap=[]
            for t in range(A,g.arena.max_control_steps):
                g.tick(t)
                if t==A:
                    sig=fingerprint([g.latest,g.inputs,g.phase,g.status,g.rivals_cmd(),g.flag.int()])
                    if i==0:
                        initial,initial2=sig,g.mark
                        seq=torch.cat((g.previous,g.latest[:,None]),1)
                        root=dict(x=seq,stage=g.phase,eligible=g.flag,fresh=g.is_fresh,base=g.status,
                              role=g.idx//(2*n),side=g.side,board=seed+(g.idx//2)%n,**g.root)
                    assert (sig,g.mark)==(initial,initial2)
                    option=g.option.clone()
                stage.append(g.state[g.player,0].int())
                if t<A+40:motion.append(g.rivals_cmd())
                # Kept out of the control interface. True min edge separation per sampled tick.
                q=wp.to_torch(g.arena.data.qpos)[:,:4]
                diff=abs(q[:,:2]-q[:,2:4])-.294
                gap.append(torch.maximum(diff[:,0],diff[:,1]))
                if t+1-A in (8,20,40,60,90,120):react.append(g.telemetry())
            result=g.result()
            out.append(dict(action=g.first,second=g.second,option=option,trajectory=torch.stack(react,1),
               cmd=torch.stack(motion,1),sequence=torch.stack(stage,1).byte(),edge=torch.stack(gap,1),
               turn=torch.stack(g.turns,1),choice=torch.stack(g.adjust,1),local=torch.stack(g.approach,1),
               **g.sub,**{k:result[k].clone() for k in ("points","regular","score","health","risk")}))
            print(tag,"pass",i,int(g.flag.sum()),round(time.monotonic()-start,2),flush=True)
        ix=torch.as_tensor(np.argsort(allocation,0).T.copy(),device=g.device)
        rows={k:torch.stack([r[k] for r in out],1)[g.idx[:,None],ix] for k in out[0]}
        assert torch.equal(rows['action'][:,:3],torch.arange(3,device=g.device).expand(count,3))
        assert torch.equal(rows['action'][:,3:],root['swing'][:,None].expand(count,4))
        data={k:v.cpu().numpy() for k,v in dict(**root,**rows).items()}
    np.savez_compressed(dst/"data.npz",**data,allocation=allocation)
    meta.update(first_hash=initial,second_hash=initial2,sha=digest(dst/"data.npz"),seconds=time.monotonic()-start)
    save(dst/"manifest.json",meta)

if __name__=="__main__":
    name=sys.argv[1]
    if name=="freeze":
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,plan())
    else:
        assert read(LOCK)==plan()
        if name.endswith("_gold"):gold(name[:-5])
        else:collect(name)
