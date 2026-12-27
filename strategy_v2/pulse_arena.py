"""Paired nested rewinds. First force occurs after identical simultaneous observations."""
from argparse import Namespace
import sys,time
import numpy as np
import torch,warp as wp
from strategy_v2.watch_collect import RIVALS,order,config,setup,check_model,fingerprint
from strategy_v2.mind_arena import MindGames
from strategy_v2.end_actions import intervene
from strategy_v2.watch_rule import row
from strategy_v2.lanes_motion import steer,fresh
from strategy_v2.strategy_trials import trial,MatchRunner,ClosingSkills,protocol
from strategy_v2.pulse_data import OUT,MODEL,ROOT,digest,read,save
from strategy_v2.pulse_net import PLAN,design

ROSTER=list(RIVALS)+["read","press","chase","returner"]
SETS={"main":(20400000,False,80),"noise":(20410000,True,80),"small":(20425000,True,1)}
A,B=520,680
LOCK=OUT/"plan.json"

def plan():
    assert read(PLAN)==design()
    model=read(MODEL/"main.json")
    assert model["plan"]==digest(PLAN) and model["onnx"]==digest(MODEL/"pulse.onnx")
    assert read(MODEL/"trees.json")["weights"]==digest(MODEL/"extra.npz")
    assert all(not set(model["boards"])&set(range(s,s+n)) for s,_,n in SETS.values())
    return dict(roles=ROSTER,sets={k:list(v) for k,v in SETS.items()},fit=digest(MODEL/"main.json"),sim=setup(),
       deps={k:digest(ROOT/k) for k in ("pulse_arena.py","watch_rule.py","lanes_motion.py","strategy_trials.py","watch_metric.py","watch_alt.py","feint_plan.py")},
       time=[78,102],arms=[["stay","probe"],["stay","probe","direct","repeat-stay"]],
       primary="Advance minus old, external all complete worlds main + noise shared PPO golden, paired stratified board bootstrap 16384 draws, 95% CI. Require lower > 0 and no increased observed alerts. Also check external/domain and internal regulation.",
       secondary="Pulse vs old, advance vs pulse, reaction vs pulse, joint, tree, rush, hold and repeat. Motion and response forecasts scored on leaf forks under unmodified early play only. Network 78 forecasts late action only.",
       feedback="Read control every tick incl 111s. Replace strategy only for guarding fresh player. Seven-velocity avoidance on this side only from first release, for all release arms.",
       telemetry="No reference information enters choice. Selection uses local 0.6 s tape, own stage and age. Other trajectories collected to score detection and joint event predictions.")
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

class Run(MindGames):
    def before(self,n):
        rival=(2*self.idx+1-self.side)[len(RIVALS)*2*n:]
        self.code[rival]=torch.tensor([4,5,6,7],device=self.device,dtype=self.code.dtype).repeat_interleave(2*n)
        self.assign()
        self.tape=torch.zeros((self.n,171,58),device=self.device)
        self.released=torch.zeros_like(self.idx,dtype=torch.bool)
        self.records+=("tape","released")
    def control(self,t,car,k,sums):
        i=self.player
        if t%4==0 and t<=B:self.tape[:,t//4]=row(torch,self.hist,self.ctx[i])
        if t not in (A,B):return super().control(t,car,k,sums)
        stage=self.state[i,0].clone()
        ok=fresh(k[i])
        act=torch.where((stage==8)&ok&(self.offer<3),self.offer,0)
        self.mark=fingerprint([self.tape,car,k,sums,self.state,self.h,self.now,self.future,self.released.int(),
            wp.to_torch(self.arena.data.qpos),wp.to_torch(self.arena.data.qvel)]+[h for _,_,h in self.nets])
        self.released.logical_or_(act>0)
        code=torch.zeros_like(self.code)
        code[i]=act.int()
        self.entry=dict(stage=stage,fresh=ok,act=act,base=self.telemetry())
        m,f,choice=intervene(torch,0,code,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)
        self.entry["option"]=choice[i].clone()
        return m,f
    def handle(self,cars,kin,ticks,active,mask,chosen,switch,cmd):
        ans=super().handle(cars,kin,ticks,active,mask,chosen,switch,cmd)
        if self.t>=A:
            ix=self.player
            xy=wp.to_torch(ans).view(-1,2)
            me=wp.to_torch(cars).flatten(0,1)[ix,:2]
            other=wp.to_torch(kin).flatten(0,1)[ix,:5]
            request=xy[ix]
            alt,idc=steer(torch,me,other,request)
            applied=torch.where(self.released[:,None],alt,request)
            xy[ix]=applied
            self.prev_cmd[ix]=applied
            self.vchange=torch.where(self.released,idc,0).byte()
            self.trace=torch.cat((me,other,request,applied),1)
        return ans

    def segment(self,start,end,assignment):
        self.offer=torch.as_tensor(assignment,device=self.device)
        cmd=[];path=[];seq=[];turns=[];log=[]
        for t in range(start,end):
            self.tick(t)
            if t==start:
                sig=self.mark+":"+fingerprint([self.rivals_cmd(),self.entry['base']])
            if t-start<40:cmd.append(self.rivals_cmd())
            if t+1-start in (8,20,40,60,end-start):path.append(self.telemetry())
            seq.append(self.state[self.player,0].byte())
            turns.append(self.vchange)
            log.append(self.trace)
        d=dict(**self.entry,arm=self.offer,cmd=torch.stack(cmd,1),path=torch.stack(path,1),
               sequence=torch.stack(seq,1),turns=torch.stack(turns,1),local=torch.stack(log,1))
        if start==B:
            r=self.result()
            d.update({k:r[k].clone() for k in ("points","regular","score","health","risk")})
        return d,sig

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
    meta.update(plan=digest(LOCK),roles=ROSTER)
    save(dst/"design.json",meta)
    a=order(seed,count,2)
    b=np.stack([order(seed+33+i,count,4) for i in range(2)])
    g=Run(count,shared_localization=True)
    start=time.monotonic()
    def log(*text):print(tag,*text,round(time.monotonic()-start,2),flush=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        check_model(g.arena.model)
        g.before(n)
        for t in range(A):
            g.tick(t)
            if t in (249,519):log("prefix",t)
        snap=g.snapshot()
        roots=[];leaves=[];marks=[]
        for i in range(2):
            g.rewind(A,snap)
            root,first=g.segment(A,B,a[i])
            if i==0:marks.append(first)
            else:assert first==marks[0]
            second=g.snapshot()
            log("early",i,int(root["act"].sum()))
            for j in range(4):
                g.rewind(B,second)
                leaf,sig=g.segment(B,g.arena.max_control_steps,b[i,j])
                if j==0:
                    marks.append(sig)
                    root["x"]=g.tape.clone()
                else:assert sig==marks[-1]
                leaf["index"]=4*root["arm"]+leaf["arm"]
                leaves.append(leaf)
                log("leaf",i,j,int((leaf["points"]>=0).sum()))
            roots.append(root)
            del second
        def stack(ds,key):return torch.stack([r[key] for r in ds],1)
        ix=g.idx[:,None]
        p=stack(roots,"arm").argsort(1)
        q=stack(leaves,"index").argsort(1)
        data={k:v.cpu().numpy() for k,v in dict(role=g.idx//(2*n),side=g.side,board=seed+(g.idx//2)%n).items()}
        for key in roots[0]:
            data["early_"+key]=stack(roots,key)[ix,p].cpu().numpy()
        for key in leaves[0]:
            v=stack(leaves,key)[ix,q]
            data[key]=v.reshape(count,2,4,*v.shape[2:]).cpu().numpy()
    assert np.all(data["index"]==np.arange(8).reshape(2,4))
    assert (data["early_x"][:,0,:131]==data["early_x"][:,1,:131]).all()
    assert (data["cmd"][:,:,:,0]==data["cmd"][:,:,:1,0]).all()
    np.savez_compressed(dst/"data.npz",**data,allocation_a=a,allocation_b=b)
    meta.update(marks=marks,sha=digest(dst/"data.npz"),seconds=time.monotonic()-start)
    save(dst/"manifest.json",meta)
    log("done")

if __name__=="__main__":
    name=sys.argv[1]
    if name=="freeze":
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,plan())
    else:
        assert read(LOCK)==plan()
        if name.endswith("_gold"):gold(name[:-5])
        else:collect(name)
