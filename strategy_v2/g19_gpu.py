"""G19 CUDA worker. Uses the G18 vision adviser up to and including tick 24."""
import sys,time
import numpy as np
from strategy_v2.g19_run import (OUT,ROOT,TAGS,ARMS,KEEP,LOCK,TIMES,lock,rows,archive,request,sha,put,read,check,G18,OLD)
from strategy_v2.g18_live import Adviser
from strategy_v2.g18_gpu import persist
from strategy_v2.g7_options import local,allowed

def main(op,tag):
    stamp=lock()
    train=op!="test"
    if train:
        names=ARMS if tag=="fixed" else ("00",*ARMS[1:9][::-1],"again")
        if op=="probe":names=("00",)
        policy=None
    else:
        from strategy_v2.g19_live import Planner,seal
        run=seal()
        names=("ppo","00","model","repeat") if tag=="fixed" else ("model","00","ppo","repeat")
        policy=Planner()
    from strategy_v2.stable294_guarded import install,guard_layout
    engine=install()
    from strategy_v2.strategy_trials import MatchRunner,ClosingSkills,GOLD,RIVALS,DomainRandomizationConfig
    from strategy_v2.stable294_gold_gpu import Trace
    from strategy_v2.mini_geometry import check_model
    from strategy_v2.arena_v2 import _referee_v2
    import torch,warp as wp
    check(torch.cuda.is_available(),"CUDA only")
    put(OUT/"engine.json",engine)
    layout=rows(tag,train)
    side=layout["side"];ii=np.arange(len(side));n=len(ii)
    pairs=[(GOLD["ppo"],RIVALS[KEEP[r]])[::1-2*int(s)] for r,s in zip(layout["role"],side)]
    print("CUDA",torch.cuda.get_device_name(),tag,n,"worlds",op,"referee",_referee_v2.module.name,flush=True)
    class Instrument(ClosingSkills):
        def evaluate(self,cars_v2,tracks,summary,opp_kin,ticks,active,golden=False):
            self.track=tracks
            return super().evaluate(cars_v2,tracks,summary,opp_kin,ticks,active,golden)
        def execute(self,cars,kin,ticks,active,mask,chosen,switch,cmd):
            z=self.trace
            t=z.t
            d=z.data
            a=runner.arena
            # Original Trace assumes alternating sides when writing actions. Compacted
            # early-change starts have arbitrary sides. Use the explicit candidate slot.
            adviser=z.adviser
            z.adviser=None
            z.before(self,a,cars,kin,self.track,active,chosen,switch)
            z.adviser=adviser
            if t in (20,24) and adviser is not None:
                j=(t-20)//4
                hist=slice(t-20,t-14)
                use,skill,s=adviser.advise(t,d["local"][:,hist],d["tracks"][:,hist],
                    d["cmd"][:,t-5:t,0],side,d["state"][:,j],d["active"][:,t],d["route"]!=0)
                d["estimate"][:,j]=s
                if use.any():
                    ids=torch.as_tensor(np.flatnonzero(use),device=world.device)
                    dst=(ids,slot[ids])
                    wp.to_torch(chosen)[dst]=torch.as_tensor(skill[use],dtype=torch.int32,device=world.device)
                    wp.to_torch(switch)[dst]=1
                    d["route"][use]=t
            d["velocity"][:,t]=a.data.qvel.numpy()[:,:4]
            d["alerts"][:,t]=a.foul_counts.numpy()
            if 15<=t<=32:
                live=d["active"][:,t]
                if t<=24:d["obs"][:,t-15]=d["local"][:,t-15]
                else:
                    car=cars.numpy()[z.me]
                    z.previous[t]=car[:,:2].copy()
                    loc=local(car,kin.numpy()[z.me],self.track.numpy()[z.me],side,z.previous[t-4],
                        self.exec_skill.numpy()[z.me],self.exec_meta.numpy()[z.me])
                    loc[~live]=0.
                    d["obs"][:,t-15]=loc
            if t in TIMES:
                j=TIMES.index(t)
                valid=(d["route"]==20)&d["active"][:,t]
                if z.name in ("model","repeat"):
                    decision=policy.choose(j,d["obs"][:,t-20:t-14],d["cmd"][:,t-5:t,0],side,
                        d["obs"][:,4:10],d["cmd"][:,19:24,0],d["action"][:,0],valid)
                    d["request"][:,j]=decision
                act=d["request"][:,j]
                x=d["obs"][:,t-15]
                seen=(x[:,11]>.5)&(x[:,23]<.45)
                on=valid&seen&((act!=2)|allowed(x))
                d["action"][:,j]=np.where(on,act,0)
            ret=super().execute(cars,kin,ticks,active,mask,chosen,switch,cmd)
            if 24<=t<28 or 32<=t<36:
                j=int(t>=32);k=t-TIMES[j]
                u=wp.to_torch(cmd).reshape(n,2,2)
                v=u[world,slot]
                base=v.cpu().numpy().copy()
                d["native"][:,j,k]=base
                car=cars.numpy()[z.me]
                tr=kin.numpy()[z.me]
                live=d["active"][:,t]
                out=motion(d["action"][:,j],k,base,live,car,tr,d["obs"][:,TIMES[j]-15])
                changed=(out!=base).any(1)
                if changed.any():
                    use=torch.as_tensor(np.flatnonzero(changed),device=u.device)
                    u[use,slot[use]]=torch.as_tensor(out[changed],device=u.device)
            z.after(self,cmd)
            return ret
    runner=MatchRunner(n,shared_localization=True)
    runner.skills=Instrument(n)
    check_model(runner.arena.model)
    guard_layout(runner.arena)
    world=torch.arange(n,device=runner.device);slot=torch.tensor(side,device=runner.device)
    for key in names:
        path=archive(tag,key,train)
        path.parent.mkdir(exist_ok=True,parents=True)
        meta=path.with_suffix(".json")
        if meta.exists():
            old=read(meta)
            check(old["setup"]==stamp and old["raw"]==sha(path) and (train or old["test"]==run),"stale output")
            continue
        check(not path.exists(),"orphan")
        begin=time.monotonic()
        z=Trace(n,"ppo")
        z.name=key;z.s=side;z.me=(ii,side);z.order=(ii[:,None],np.stack((side,1-side),1))
        if key!="ppo":z.adviser=Adviser(n)
        runner.skills.trace=z
        d=z.data
        d.update(layout)
        d.update(action=np.zeros((n,2),"i1"),request=request(tag,key,layout) if train else np.zeros((n,2),"i1"),
              obs=np.zeros((n,18,28),"f"),native=np.zeros((n,2,4,2),"f"),velocity=np.zeros((n,400,4),"f"),
              alerts=np.zeros((n,401,2,3),"i4"))
        runner.skills.configure([("base","base")]*n)
        res=runner._run_period(layout["board"].tolist(),pairs,golden=True,
             lidar_opponent=[(bool(s),not bool(s)) for s in side],
             dr_config=DomainRandomizationConfig() if tag=="noise" else None,dr_seed=13850,diagnostics=True)
        a=runner.arena
        check(z.t==400 and install()==engine,"budget")
        for k in ("score","winner","health","valid","gold_time","foul_counts","skill_usage"):d[k]=res[k]
        d["alerts"][:,-1]=d["foul_counts"]
        d.update(settled_q=a.settled_q.numpy().copy(),gold_mask=a.flags.numpy().copy(),peaks=a.peaks.numpy().copy())
        if key!="ppo":
            check(np.array_equal(d["route"],z.adviser.taken),"G18 choice")
            d.update(offered=z.adviser.offered,response=z.adviser.response,expected=z.adviser.expected)
        compare={}
        if train and key=="00":
            for j,folder in enumerate((G18,OLD)):
                ids=layout["src"]==j
                idx=layout["idx"][ids]
                with np.load(folder/(tag+"_g18.npz")) as prev:
                    for f in ("q0","board","colors","values","params","delay","route","winner","foul_counts","qpos","cmd","active"):
                        v=d[f][ids];b=prev[f][idx]
                        compare[f]=compare.get(f,0)+int(np.any((v!=b).reshape(len(v),-1),1).sum())
            print("old replay",compare,flush=True)
            check(not any(compare.values()),"prior full-branch replay differs")
        health=d["valid"].astype(bool)
        report=dict(setup=stamp,key=key,tag=tag,train=train,n=n,valid=int(health.sum()),requests=(d["route"]==20).sum().item(),
           old=compare,device=torch.cuda.get_device_name(),peaks=d["peaks"].tolist(),test=None if train else run,
           seconds=round(time.monotonic()-begin,3))
        persist(path,d)
        report["raw"]=sha(path)
        put(meta,report)
        print(tag,key,n,report["valid"],report["requests"],report["seconds"],flush=True)
        check(health.all() and not d["peaks"][2]&~1536,"integrity")
        if train:check((d["route"]==20).all(),"early change not reproduced")
        runner.skills.trace=None
        del d,z,res
def motion(act,k,base,live,car,kin,initial):
    """Bounded speed and G7 lateral separation, native rule sidestep has priority."""
    out=base.copy()
    speed=np.linalg.norm(base,axis=1)
    fresh=(kin[:,0]>=0)&(kin[:,4]>=0)&(kin[:,4]<.45)
    enabled=live&fresh&(speed>.3801)
    slow=enabled&(act==1)
    out[slow]*=(.325/speed[slow])[:,None]
    if k<2:
        y=car[:,1];direction=np.sign(initial[:,24])
        use=enabled&(act==2)&((y-kin[:,1])*direction>=0.)&(direction!=0.)
        target=np.clip(y+direction*380.*.15,180.,1820.)
        use&=(np.abs(target-y)>=50.)
        out[use,0]=0.
        out[use,1]=(target[use]-y[use])/150.
    return out
if __name__=="__main__":main(*sys.argv[1:])
