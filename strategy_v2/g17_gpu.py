"""Opt-in G17: two full G11 vision and two PPO rollouts from the same t20 state."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import numpy as np
from strategy_v2.g17_run import (SEED,DR,TAGS,N,RIVALS_,LAYOUTS,ARMS,RECORD,END,EXTRA,
    OUT,OLD,checked,read,save,digest,lock)


def collect():
    protocol=lock()
    checked(read(OUT/"preflight.json")["protocol"]==protocol,"Missing G17 preflight")
    from strategy_v2.stable294_engine import install
    config=install()
    checked(config==read(OLD/"engine.json")["settings"],"Engine must be identical to G16")
    import torch
    import warp as wp
    import strategy_v2.g9_gpu as backend
    from strategy_v2.g13_gpu import G13,flipped_reset,VisionPrefix
    from strategy_v2.mini_geometry import install as mini,check_model
    backend.DR=DR
    geometry=mini()
    checked(geometry==read(OLD/"geometry.json"),"Geometry drift")
    save(OUT/"geometry.json",geometry)
    save(OUT/"engine.json",dict(settings=config,patch=read(OLD/"engine.json")["patch"],protocol=protocol))
    checked(torch.cuda.is_available(),"CUDA required")
    runner=None
    for tag in TAGS:
        path=OUT/(tag+".npz")
        log=path.with_suffix(".json")
        if log.exists():
            m=read(log)
            checked(m["protocol"]==protocol and m["digest"]==digest(path) and m["engine"]==digest(OUT/"engine.json"),"Changed archive")
            continue
        checked(not path.exists(),"Unpaired archive")
        t0=monotonic()
        if runner is None:
            checked(torch.cuda.mem_get_info()[0]>2300*2**20,"Insufficient free memory")
            print("GPU",torch.cuda.get_device_name(),"G17",N,flush=True)
            runner=G13(N,shared_localization=True)
        with torch.no_grad(),torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            data=run_batch(runner,tag,SEED,VisionPrefix,check_model,flipped_reset)
        checked(int(runner.arena.sim.opt.deterministic)==config["mask"],"Solver patch inactive")
        with TemporaryDirectory(dir=OUT) as tmp:
            temp=Path(tmp)/path.name
            np.savez_compressed(temp,**data)
            checked(not path.exists(),"Conflicting write")
            temp.rename(path)
        m=dict(tag=tag,seed=SEED,protocol=protocol,digest=digest(path),engine=digest(OUT/"engine.json"),
              seconds=round(monotonic()-t0,2),device=torch.cuda.get_device_name(),
              torch_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
              warp_high_mib=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2))
        save(log,m)
        print(m,flush=True)


def run_batch(self,tag,seed0,VisionPrefix,check_model,flipped_reset):
    # G13 reset and G12 mirror. The inherited tick is called without arm="spoil".
    domain,transform=tag.split("_")
    self.prepare(seed0,domain=="random")
    self.extra={}
    self.previously=np.zeros(N,bool)
    self.prefix=None
    a=self.arena
    checked(a._observed==-1 and a._controls==0,"Already observed")
    q,c,v=[u.numpy().copy() for u in (a.q0,a._colors,a._values)]
    if transform=="B":
        q,c,v=flipped_reset(q,c,v)
        a.q0.assign(q)
        a.data.qpos.assign(q)
        a._colors.assign(c)
        a._values.assign(v)
    checked(np.array_equal(q,a.data.qpos.numpy()) and np.array_equal(q,a.q0.numpy()),"Reset pose")
    checked(np.array_equal(c,a._colors.numpy()) and np.array_equal(v,a._values.numpy()),"Reset labels")
    checked(not a.data.qvel.numpy().any(),"Nonzero initial velocity")
    params=a.dr_params.numpy().copy()
    delay=a.dr_delay.numpy().copy()
    checked(not a._lidar_mask.numpy().any(),"Tracker mismatch")
    checked(a.max_control_steps==400 and a.golden,"Wrong period")
    check_model(a.model)
    sizes=np.stack([a.model.geom(k+"_plate").size[:2] for k in ("red","white")])*2000.
    checked(np.allclose(sizes,294.,atol=.0001),"Incorrect car geometry")
    dr=a.dr_params.numpy().reshape(len(RIVALS_),LAYOUTS,2,-1)
    checked((dr==dr[:1,:,:1]).all(),"Domain randomization mismatch")
    self.start_tick=-1
    self.states={}
    for t in range(20):
        self.tick(t)
    snapshot=self.checkpoint()
    self.prior=self.truth()
    self.start_tick=20
    order=(0,2,3,1) if domain=="main" else (2,0,1,3)
    rows={}
    for code in order:
        self.restore(20,snapshot)
        self.states={}
        self.previously=np.zeros(N,bool)
        self.prefix=VisionPrefix() if code in (2,3) else None
        h=sha256()
        for dst,_ in snapshot[0]:
            h.update(dst.numpy().tobytes())
        for dst,_ in snapshot[1]:
            h.update(dst.cpu().numpy().tobytes())
        for t in range(20,a.max_control_steps):
            self.tick(t)
        if self.fork_x is None:
            self.fork_x=self.rec[20][1].copy()
        finish=a.finish()
        r={k:finish[k].numpy().copy() for k in ("score","gold_time","winner","health","valid","foul_counts","settled_q","gold_mask")}
        r.update(prefix=h.hexdigest(),state=np.stack([self.states[20],self.states[24]],1))
        for j,k in enumerate(("active","local","cmd","skills","override","qpos","contact","tracks","pressure")):
            r[k]=np.stack([self.rec[t][j] for t in range(RECORD,END+1)],1)
        for j,k in enumerate(("later_live","later_q","later_cmd","later_skill")):
            r[k]=np.stack([self.extra[t][j] for t in EXTRA],1)
        rows[code]=r
        checked(r["override"].max()<=1 and r["override"].sum(1).max()<=1,"Unplanned override")
        print(tag,ARMS[code],"valid",int(r["valid"].sum()),"interventions",int(r["override"].sum()),flush=True)
    z={k:np.stack([rows[i][k] for i in range(4)]) for k in rows[0]}
    checked(len(set(z["prefix"]))==1,"Unequal snapshots")
    z.update(colors=c,values=v,q0=q,params=params,delay=delay,sizes=sizes,dr=dr[0,:,0].copy(),
            board=a.seeds.numpy().copy(),trackers=a._lidar_mask.numpy().copy(),side=self.s.copy(),
            opponent=np.arange(N)//(2*LAYOUTS),domain=np.full(N,int(domain=="random")),
            orientation=np.full(N,int(transform=="B")),order=np.asarray(order))
    return z


if __name__=="__main__":
    collect()
