"""Paired live rollout against frozen rivals plus bilateral self-play.
No precomputed model choices are substituted into the simulated controls.
"""
from argparse import ArgumentParser,Namespace
from time import monotonic
import torch,warp as wp
from pathlib import Path
import numpy as np
from strategy_v2.end_net import OUT,MODEL,MIND,ROOT,read,save,digest,Committee,augment,load_model,choose,spec
from strategy_v2.end_collect import tiebreak,MindGames,vector,intervene,TIMES,config,RIVALS,fingerprint
from strategy_v2.mind_features import features
from strategy_v2.end_noise import table,cdf,noisy
from strategy_v2.fork20 import tensors

TAGS={"verify":(17300000,False,32),"dr":(17310000,True,32),"mini":(17320000,True,1)}
NAMES=("read","model","fixed","repeat")
GAMES=("read","model","fixed")
PLAN=OUT/"test.json"

def proposal():
    return dict(names=list(NAMES),internal=list(GAMES),roots={k:list(v) for k,v in TAGS.items()},train=spec(),
        sources={k:digest(ROOT/k) for k in ("end_arena.py","end_actions.py","end_noise.py","end_report.py")},
        cdf=table().tolist(),seed_offset=4721,
        policy="Choose the fixed pair using complete train trees only. Frozen two-stage option policy, no training/evaluation crossover.",
        target="Primary: model vs mean of read and its duplicate among four-valid baseline-sensor starts. 16384 paired resamples by board stratified by domain. Use total wins including PPO tiebreak; require positive lower 95% before promotion. No selection on actual intervention.",
        stress="Secondary: delay candidate chess observations by one camera exposure after first frame. Apply synthetic D54 near-only glyph+front confusion table to known team/values only. Keep simulator view polygons, role-neutral measurement noise and lidar. Not a D54 digital twin.",
        league="Secondary: same policy on both cars until 102 s then rival read/model/fixed. No gold. 4 randomized orders on same prefix; inspect win/loss/draw.")
class Live(MindGames):
    def prepare_all(self,args,pairs,tag,model,weight,select):
        self.init(args,pairs,external=True)
        self.main=len(RIVALS)*args.layouts*2
        self.ext=self.main*2
        self.rival=(self.idx*2+1-self.side)[self.ext:]
        self.observed=torch.cat((self.player,self.rival))
        self.code[self.rival]=4
        self.assign()
        self.extra=torch.zeros_like(self.hist[self.ext:])
        self.last_image=torch.zeros_like(wp.to_torch(self.arena.detections)[self.main:self.ext,0])
        self.records+=("extra","last_image")
        self.dist=torch.tensor(cdf(table()),device=self.device,dtype=torch.float32)
        self.sensor=self.idx[self.main:self.ext]
        self.seed=args.seed
        self.rng=torch.Generator(device=self.device)
        self.frozen=torch.tensor(select,device=self.device)
        self.policies=torch.arange(3,device=self.device).repeat_interleave(2*args.layouts)
        self.prior=load_model(MIND/"model")
        self.models=[]
        for name in ("first","second"):
            net=Committee()
            assert digest(model/(name+".pt"))==weight["files"][name]["weights"]
            state=torch.load(model/(name+".pt"),weights_only=True,map_location="cpu")
            if tag=="mini":
                state={k:v for i in range(3) for k,v in [(key.replace("members.0.",f"members.{i}."),val) for key,val in state.items()]}
            net.load_state_dict(state)
            self.models.append(net.cuda().eval())
    def tick(self,t):
        if t==0 or (3*t)//4!=(3*(t-1))//4:
            _,im,_,_=self.arena.observe()
            rows=wp.to_torch(im)
            sl=self.sensor,self.side[self.sensor]
            image=rows[sl]
            self.rng.manual_seed(self.seed+t*129)
            sample=torch.rand(image.shape[:2],generator=self.rng,device=self.device)
            corrupted=noisy(torch,image,self.dist,sample)
            rows[sl]=self.last_image if t else corrupted
            self.last_image.copy_(corrupted)
        super().tick(t)
    def control(self,t,car,k,sums):
        if t%2==0:
            h=features(torch,t*.15,self.ctx,self.now,car,k,sums,self.teams,self.old,self.prev_cmd)
            self.extra.copy_(torch.roll(self.extra,-1,1))
            self.extra[:,-1]=h[self.rival]
        if t not in TIMES:return super().control(t,car,k,sums)
        j=TIMES.index(t)
        ix=self.observed
        hist=torch.cat([self.hist,self.extra])
        raw=vector(torch,hist,self.ctx[ix],self.state[ix],self.previous)
        pred=self.prior(hist)[0]
        win,adv,movement,change,sd=self.models[j](augment(raw,pred))
        assert torch.isfinite(adv).all()
        offered=choose(adv)
        arm=torch.cat([self.arm,self.policies])
        decision=torch.where(arm==1,offered,torch.where(arm==2,self.frozen[j],0))
        act=torch.zeros_like(self.code)
        act[ix]=decision.int()
        self.previous=decision
        if j==0:self.start_hash=fingerprint([raw,car,k,self.h,self.state,wp.to_torch(self.arena.data.qpos),
                        wp.to_torch(self.arena.data.qvel),self.last_image,adv])
        m,f,choice=intervene(torch,j,act,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)
        self.probe.append(dict(chosen=decision,offered=offered,actual=choice[ix],adv=adv,raw=raw,
                         prior=pred,win=win,cmd=movement,change=change,sd=sd))
        return m,f

def schedule(seed,m):
    rng=np.random.default_rng(seed+4721)
    return np.argsort(rng.random((4,m)),axis=0)

@torch.no_grad()
def run(tag):
    smoke=tag=="mini"
    path=OUT/tag
    path.mkdir(parents=True,exist_ok=True)
    if (path/"games.json").exists():raise FileExistsError(path)
    if not smoke:assert proposal()==read(PLAN)
    seed,dr,n=TAGS[tag]
    args=Namespace(name=tag,layouts=n,seed=seed,dr=dr)
    pairs=[("read",v) for v in list(RIVALS)*2+["br2"]*len(GAMES)]
    m=len(pairs)*2*n
    order=schedule(seed,m)
    meta=config(args,pairs)
    model=OUT/"dry" if smoke else MODEL
    fit=read(model/"fit.json")
    if smoke:
        # Use the single-member pilot for all three members, for wiring only.
        fixed=[2,1]
        gold=dict(valid=[True]*m,winner=[-1]*m)
    else:
        assert fit["protocol"]==spec() and not fit["smoke"]
        fixed=read(OUT/"audit.json")["fixed"]
        g,meta["gold"]=tiebreak(tag,seed,dr,n)
        gold={k:g[k]*2+[v]*(n*2*3) for k,v in (("winner",-1),("valid",True))}
        meta.update(protocol=digest(PLAN),selection=digest(OUT/"audit.json"))
    meta.update(model=digest(model/"fit.json"),fixed=fixed,order=order.tolist(),smoke=smoke)
    g=Live(m,shared_localization=True)
    start=monotonic()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.prepare_all(args,pairs,tag,model,fit,fixed)
        A,B=TIMES
        for j in range(A-4 if smoke else 0,A):
            g.tick(j)
            if j in (229,499):print(tag,m,j,round(monotonic()-start,2),flush=True)
        snap=g.snapshot()
        records=[]
        probes=[]
        for i in range(4):
            g.rewind(A,snap)
            g.arm=torch.as_tensor(order[i],device=g.device)
            g.previous=torch.full_like(g.observed,-1)
            g.probe=[]
            for j in range(A,g.arena.max_control_steps):
                g.tick(j)
                if j==A:
                    if not i:mark=g.start_hash
                    assert g.start_hash==mark
            result=g.result(gold)
            records.append(tensors({k:result[k] for k in ("score","points","regular","health","risk")}))
            probes.append(g.probe)
            print(tag,m,"pass",i,round(monotonic()-start,2),flush=True)
        raw={k:torch.stack([torch.stack([r[k] for r in x]) for x in probes]).cpu().numpy() for k in probes[0][0]}
        np.savez_compressed(path/"probe.npz",**raw)
        meta.update(initial=mark,records=records,probe=digest(path/"probe.npz"),seconds=monotonic()-start)
        save(path/"games.json",meta)
if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("tag",choices=["freeze",*TAGS])
    a=p.parse_args()
    if a.tag=="freeze":
        if PLAN.exists():raise FileExistsError(PLAN)
        save(PLAN,proposal())
    else:run(a.tag)
