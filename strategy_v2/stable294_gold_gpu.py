"""Explicit CUDA worker. Instrument only ClosingSkills.execute inside the original strategy_trials.trial."""
from pathlib import Path
import sys
import time
import tempfile
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from strategy_v2.stable294_gold import ARMS,N,KEYS,OUT,SRC,SETS,ROLES,seal,prior,digest,check,load,put
from strategy_v2.g7_options import local
from strategy_v2.g13_policy import VisionPrefix


class Trace:
    """One complete period, in original role/board/side order. Record both players."""
    def __init__(self,n,arm):
        self.i=np.arange(n)
        self.s=self.i%2
        self.me=(self.i,self.s)
        self.order=(self.i[:,None],np.stack((self.s,1-self.s),1))
        self.adviser=VisionPrefix() if arm=="vision" else None
        self.n=n
        self.previous={}
        self.t=0
        self.data=d=dict(role=self.i//192,side=self.s)
        for name,shape,dtype in (
            ("active",(400,),bool),("qpos",(400,100),"f"),("cmd",(400,2,2),"f"),("skill",(400,2),np.int16),
            ("local",(10,28),"f"),("tracks",(10,32,6),"f"),("state",(2,6),"f"),
            ("route",(),np.int8),("estimate",(2,),"f")):
            d[name]=np.zeros((n,*shape),dtype)

    def before(self,b,a,cars,kin,tracks,active,chosen,switch):
        t=self.t
        check(t==a._controls and a.golden and a.max_control_steps==400,"Bad simulation tick")
        z=self.data
        if t==0:
            for key,name in (("board","seeds"),("colors","_colors"),("values","_values"),
                             ("params","dr_params"),("delay","dr_delay"),("sensors","_lidar_mask"),("q0","q0")):
                z[key]=getattr(a,name).numpy().copy()
        mask=active.numpy().astype(bool)
        z["active"][:,t]=mask
        z["qpos"][:,t]=a.data.qpos.numpy()
        z["qpos"][~mask,t]=0.
        if t<11 or t>24:
            return
        car=cars.numpy()[self.me]
        self.previous[t]=car[:,:2].copy()
        if t<15:
            return
        tr=tracks.numpy()[self.me]
        old=b.exec_skill.numpy()[self.me]
        state=local(car,kin.numpy()[self.me],tr,self.s,self.previous[t-4],old,b.exec_meta.numpy()[self.me])
        state[~mask]=0.
        z["local"][:,t-15]=state
        z["tracks"][:,t-15]=tr[:,:,:6]
        if t not in (20,24):
            return
        j=(t-20)//4
        aff=b.best_aff.numpy()[self.me][:,[0,2,10]]
        eta=np.where(aff[:,:,0]>.5,aff[:,:,4],1.e4)
        z["state"][:,j]=np.column_stack((eta,old,chosen.numpy()[self.me],switch.numpy()[self.me]))
        if self.adviser is None:
            return
        window=slice(t-20,t-14)
        use,skill,score=self.adviser.advise(t,z["local"][:,window],z["tracks"][:,window],
                z["cmd"][:,t-5:t,0],self.s,z["state"][:,j],mask,z["route"]!=0)
        z["estimate"][:,j]=score
        if use.any():
            # Same assignment as G13.request. Do not modify the opponent's decision.
            import torch
            import warp as wp
            where=torch.as_tensor(np.flatnonzero(use),device=wp.to_torch(chosen).device,dtype=torch.long)
            slot=(where,where%2)
            wp.to_torch(chosen)[slot]=torch.as_tensor(skill[use],dtype=torch.int32,device=where.device)
            wp.to_torch(switch)[slot]=1
            z["route"][use]=t

    def after(self,b,cmd):
        t=self.t
        z=self.data
        off=~z["active"][:,t]
        z["cmd"][:,t]=cmd.numpy().reshape(self.n,2,2)[self.order]
        z["cmd"][off,t]=0.
        z["skill"][:,t]=b.exec_skill.numpy()[self.order]
        z["skill"][off,t]=-1
        self.t+=1


def persist(path,data):
    # Compression level 1 is enough for padded post-event fields.
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        new=Path(tmp)/path.name
        with ZipFile(new,"w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
            for k,v in data.items():
                with archive.open(k+".npy","w",force_zip64=True) as stream:
                    np.lib.format.write_array(stream,np.ascontiguousarray(v),allow_pickle=False)
        check(not path.exists(),"Existing trajectory")
        new.rename(path)


def collect(tag):
    check(tag in SETS,"Domain")
    protocol=seal()
    source=prior(tag)
    seed,dr,n=SETS[tag]
    from strategy_v2.stable294_engine import install
    engine=install()
    from strategy_v2.stable294_trial import design,bind
    check(design()==load(SRC/"design.json") and engine==load(SRC/"design.json")["engine"],"Trial provenance")
    a,_=bind()
    base=a.base
    check(list(base.RIVALS)==list(ROLES),"Role order")
    from strategy_v2.strategy_trials import protocol as baseline
    import torch
    ref=load(SRC/(tag+"_gold.json"))
    check(ref["info"]==base.setup() and ref["sha"]==baseline()["sha256"],"Old simulation configuration")

    class Instrument(base.ClosingSkills):
        def evaluate(self,cars_v2,tracks,summary,opp_kin,ticks,active,golden=False):
            self.camera_tracks=tracks
            return super().evaluate(cars_v2,tracks,summary,opp_kin,ticks,active,golden)

        def execute(self,cars_v2,opp_kin,ticks,active,side_mask,chosen_skill,do_switch,cmd):
            self.trace.before(self,runner.arena,cars_v2,opp_kin,self.camera_tracks,active,chosen_skill,do_switch)
            ret=super().execute(cars_v2,opp_kin,ticks,active,side_mask,chosen_skill,do_switch,cmd)
            self.trace.after(self,cmd)
            return ret

    runner=None
    for arm in ARMS:
        path=OUT/(tag+"_"+arm+".npz")
        meta=path.with_suffix(".json")
        if meta.exists():
            m=load(meta)
            check(m["digest"]==digest(path) and m["protocol"]==protocol and m["tag"]==tag and m["arm"]==arm,"Changed raw archive")
            continue
        check(not path.exists(),"Unsealed archive")
        t0=time.monotonic()
        if runner is None:
            check(torch.cuda.is_available(),"CUDA required")
            print("GPU",torch.cuda.get_device_name(),tag,N,flush=True)
            runner=base.MatchRunner(N,shared_localization=True)
            runner.skills=Instrument(N)
            base.check_model(runner.arena.model)
        trace=Trace(N,arm)
        runner.skills.trace=trace
        result=base.trial(runner,["ppo"],list(ROLES),seed,n,True,dr)
        check(trace.t==400 and int(runner.arena.sim.opt.deterministic)==engine["mask"],"Bad engine or horizon")
        d=trace.data
        d.update({k:np.asarray(result[k]) for k in KEYS})
        d.update(settled_q=runner.arena.settled_q.numpy().copy(),gold_mask=runner.arena.flags.numpy().copy())
        drift={k:int(np.any((d[k]!=source[k]).reshape(N,-1),axis=1).sum()) for k in KEYS}
        persist(path,d)
        m=dict(protocol=protocol,tag=tag,arm=arm,original=digest(SRC/(tag+"_gold.json")),digest=digest(path),
               changed_from_old=drift,valid=int(d["valid"].sum()),requested=int((d["route"]!=0).sum()),
               seconds=round(time.monotonic()-t0,3),device=torch.cuda.get_device_name())
        put(meta,m)
        print(m,flush=True)
        del d,trace,result
        runner.skills.trace=None


if __name__=="__main__":
    collect(sys.argv[1])
