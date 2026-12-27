"""CUDA acquisition in the installed Mini arena. The two players run unmodified PPO/role controllers
except for the same bounded velocity callbacks at t24 and t32 as in G19. No G18 prerequisites."""
import sys,time
import numpy as np
from strategy_v2.g20_run import (ROOT,OUT,TIMES,lock,TEST,check,sha,read,put,rows,request,file,ROLES,ARMS,CONTROL)
from strategy_v2.g19_gpu import motion
from strategy_v2.g7_options import local,allowed
from strategy_v2.g18_gpu import persist

def main(stage,tag):
    stamp="probe" if stage=="probe" else lock()
    if stage=="hold":
        from strategy_v2.g20_live import Player,seal
        frozen=seal()
    else:frozen=None
    from strategy_v2.stable294_guarded import install,guard_layout
    engine=install()
    from strategy_v2.strategy_trials import MatchRunner,ClosingSkills,GOLD,RIVALS,DomainRandomizationConfig
    from strategy_v2.g20_proof import Evidence
    from strategy_v2.mini_geometry import check_model
    from strategy_v2.stable294_capacity import check_peaks
    import torch,warp as wp
    check(torch.cuda.is_available(),"CUDA required")
    check(engine==read(OUT.parent/"g19/engine.json"),"guarded Mini configuration")
    if stage=="probe":
        layout=rows("fit",tag)
        layout={k:v.reshape(4,-1)[:,:8].reshape(-1) for k,v in layout.items()}
        layout["board"]=layout["board"]+200000
        names=("20",)
    else:
        layout=rows(stage,tag)
        names=ARMS if stage=="fit" else CONTROL
        if tag=="noise":names=names[::-1]
        put(OUT/"engine.json",engine)
    side=layout["side"]
    n=len(side);ii=np.arange(n)
    me=(ii,side);order=(ii[:,None],np.column_stack((side,1-side)))
    pairs=[(GOLD["ppo"],RIVALS[ROLES[r]])[::1-2*int(s)] for r,s in zip(layout["role"],side)]
    print("CUDA",torch.cuda.get_device_name(),stage,tag,n,flush=True)
    class Instrument(ClosingSkills):
        def evaluate(self,cars_v2,tracks,summary,opp_kin,ticks,active,golden=False):
            self.track=tracks
            return super().evaluate(cars_v2,tracks,summary,opp_kin,ticks,active,golden)
        def execute(self,cars,kin,ticks,active,mask,chosen,switch,cmd):
            t=self.step
            a=runner.arena
            check(a._controls==t and a.golden and a.max_control_steps==400,"match clock")
            live=active.numpy().astype(bool)
            d["active"][:,t]=live
            d["qpos"][:,t]=a.data.qpos.numpy()
            d["qpos"][~live,t]=0.
            d["alerts"][:,t]=a.foul_counts.numpy()
            if 15<=t<=35:
                car=cars.numpy()[me]
                previous[t]=car[:,:2].copy()
                if t>=19:
                    tr=self.track.numpy()[me]
                    x=local(car,kin.numpy()[me],tr,side,previous[t-4],self.exec_skill.numpy()[me],self.exec_meta.numpy()[me])
                    x[~live]=0.
                    d["obs"][:,t-19]=x
                    d["car"][:,t-19]=car[:,:2]
                    d["kin"][:,t-19]=kin.numpy()[me][:,:5]
                    if t in TIMES:
                        j=TIMES.index(t)
                        d["tracks"][:,j]=tr[:,:,:6]
                        if player is not None:
                            # Only six local observations, five previously sent commands and local tracks.
                            def history(k):
                                v=TIMES[k]
                                return d["obs"][:,v-24:v-18],d["cmd"][:,v-5:v,0],d["tracks"][:,k]
                            act=player.choose(j,history(j),history(0),side,d["action"][:,0],live)
                            d["request"][:,j]=act
                        act=d["request"][:,j]
                        on=live&(x[:,11]>.5)&(x[:,23]<.45)&((act!=2)|allowed(x))
                        d["action"][:,j]=np.where(on,act,0)
            if t<=40:diagnostic.before(t,self,cars)
            ret=super().execute(cars,kin,ticks,active,mask,chosen,switch,cmd)
            if t<=40:diagnostic.record(t,a,self,cars,kin,chosen,switch)
            if 24<=t<28 or 32<=t<36:
                j=int(t>=32);k=t-TIMES[j]
                u=wp.to_torch(cmd).reshape(n,2,2)
                base=u[w,s].cpu().numpy().copy()
                d["native"][:,j,k]=base
                out=motion(d["action"][:,j],k,base,live,car,d["kin"][:,t-19],d["obs"][:,TIMES[j]-19])
                diff=(out!=base).any(1)
                if diff.any():
                    use=torch.as_tensor(np.flatnonzero(diff),device=u.device)
                    u[use,s[use]]=torch.as_tensor(out[diff],device=u.device)
            d["cmd"][:,t]=cmd.numpy().reshape(n,2,2)[order]
            d["cmd"][~live,t]=0.
            d["skill"][:,t]=self.exec_skill.numpy()[order]
            d["skill"][~live,t]=-1
            self.step+=1
            return ret
    runner=MatchRunner(n,shared_localization=True)
    runner.skills=Instrument(n)
    check_model(runner.arena.model)
    guard_layout(runner.arena)
    w=torch.arange(n,device=runner.device)
    s=torch.as_tensor(side,device=runner.device)
    for key in names:
        path=file(stage,tag,key)
        path.parent.mkdir(parents=True,exist_ok=True)
        meta=path.with_suffix(".json")
        if meta.exists():
            old=read(meta)
            check(old["raw"]==sha(path) and old["setup"]==stamp and old["seal"]==frozen,"invalid resumption")
            continue
        check(not path.exists(),"orphan raw file")
        start=time.monotonic()
        previous={}
        player=Player("pointer" if key=="repeat" else key) if key in ("pointer","plain","forest","repeat") else None
        d=dict(**layout,request=request(key,layout))
        for field,shape,dtype in (("active",(400,),bool),("qpos",(400,100),"f"),("cmd",(400,2,2),"f"),
            ("skill",(400,2),"i2"),("alerts",(401,2,3),"i4"),("native",(2,4,2),"f"),("action",(2,),"i1"),
            ("obs",(17,28),"f"),("car",(17,2),"f"),("kin",(17,5),"f"),("tracks",(2,32,6),"f")):
            d[field]=np.zeros((n,*shape),dtype=dtype)
        diagnostic=Evidence(n,runner.skills.dev,side,d)
        runner.skills.configure([("base","base")]*n)
        runner.skills.step=0
        res=runner._run_period(layout["board"].tolist(),pairs,golden=True,lidar_opponent=[(bool(k),not bool(k)) for k in side],
             dr_config=DomainRandomizationConfig() if tag=="noise" else None,dr_seed=13850,diagnostics=True)
        a=runner.arena
        check(runner.skills.step==400 and install()==engine,"incomplete")
        for field in ("score","winner","health","valid","gold_time","foul_counts","skill_usage"):d[field]=res[field]
        d["alerts"][:,-1]=d["foul_counts"]
        for field,name in (("q0","q0"),("colors","_colors"),("values","_values"),("params","dr_params"),
                           ("delay","dr_delay"),("sensors","_lidar_mask"),("settled_q","settled_q"),
                           ("gold_mask","flags"),("peaks","peaks")):d[field]=getattr(a,name).numpy().copy()
        check(np.array_equal(d["board"],a.seeds.numpy()),"seed mapping")
        d["overflow"]=a.data.overflow.numpy().copy()
        check(check_peaks(d["peaks"],d["overflow"],d["health"])["capacity_clear"],"capacity")
        persist(path,d)
        report=dict(setup=stamp,seal=frozen,tag=tag,key=key,stage=stage,n=n,raw=sha(path),valid=int(d["valid"].sum()),
                   device=torch.cuda.get_device_name(),seconds=round(time.monotonic()-start,3),peaks=d["peaks"].tolist())
        put(meta,report)
        print(tag,key,report["valid"],n,report["seconds"],flush=True)
        del diagnostic,d,player,res
if __name__=="__main__":main(*sys.argv[1:])
