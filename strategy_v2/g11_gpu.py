"""G11 two-stage archive. CUDA only for collection, G9 base class remains frozen."""
from hashlib import sha256
from time import monotonic
import numpy as np
import torch
import warp as wp
from strategy_v2.g11_design import N,SHAPE,RIVALS_,LAYOUTS,FORK,RECORD,END,OUT,SEEDS,DR,ARMS,design,checked,save,read,digest
import strategy_v2.g9_gpu as backend
from strategy_v2.mini_geometry import install,check_model


class G11(backend.GoldBranches):
    @torch.no_grad()
    def collect(self,tag,seed0):
        self.prepare(seed0,tag=="random")
        a=self.arena
        checked(not a._lidar_mask.numpy().any(),"Tracker mismatch")
        checked(a.max_control_steps==400 and a.golden,"Wrong period")
        check_model(a.model)
        sizes=np.stack([a.model.geom(k+"_plate").size[:2] for k in ("red","white")])*2000.
        checked(np.allclose(sizes,294.,atol=.0001),"Incorrect car geometry")
        dr=a.dr_params.numpy().reshape(len(RIVALS_),LAYOUTS,2,-1)
        checked((dr==dr[:1,:,:1]).all(),"Domain randomization mismatch")
        self.start_tick=-1
        self.states={}
        for t in range(FORK):
            self.tick(t)
        checked([a.model.geom(k+"_plate").id for k in ("red","white")]==[4,5],"Car geom order")
        checked([a.model.geom(f"d{i}").id for i in range(32)]==list(range(6,38)),"Piece geom order")
        checked(int(a.model.opt.cone)==0,"Only pyramidal contacts supported")
        snap20=self.checkpoint()
        p20=self.truth()
        for t in range(20,24):
            self.tick(t)
        self.f20=self.rec[20][1].copy()
        snap24=self.checkpoint()
        p24=self.truth()
        self.f24=None
        rows={}
        order=("ppo","repeat","late","race") if tag=="main" else ("late","repeat","ppo","race")
        for arm in order:
            self.start_tick=20 if arm=="race" else 24
            snap,self.prior=(snap20,p20) if arm=="race" else (snap24,p24)
            self.fork_x=self.f20 if arm=="race" else self.f24
            self.restore(self.start_tick,snap)
            h=sha256()
            for dst,_ in snap[0]:
                h.update(dst.numpy().tobytes())
            for dst,_ in snap[1]:
                h.update(dst.cpu().numpy().tobytes())
            for t in range(self.start_tick,a.max_control_steps):
                self.tick(t,arm)
            if self.f24 is None:
                self.f24=self.rec[24][1].copy()
            end=a.finish()
            r=rows[arm]={k:end[k].numpy().copy() for k in ("score","gold_time","winner","health","valid","foul_counts")}
            r["prefix"]=h.hexdigest()
            r["state"]=np.stack([self.states[20],self.states[24]],1)
            for j,key in enumerate(("active","local","cmd","skills","override","qpos","contact","tracks","pressure")):
                r[key]=np.stack([self.rec[t][j] for t in range(RECORD,END+1)],1)
            print(tag,arm,"valid",int(r["valid"].sum()),"overrides",int((r["override"]>0).any(1).sum()),flush=True)
        data={k:np.stack([rows[arm][k] for arm in ARMS]) for k in rows["ppo"]}
        checked(len(set(data["prefix"][[0,1,3]]))==1,"Checkpoint mismatch")
        checked(np.array_equal(data["cmd"][:, :,FORK-RECORD,1],np.broadcast_to(data["cmd"][0,:,FORK-RECORD,1],(4,N,2))),"First opponent command")
        data.update(colors=a._colors.numpy().copy(),dr=dr[0,:,0].copy(),sizes=sizes,board=a.seeds.numpy().copy(),trackers=a._lidar_mask.numpy().copy())
        return data


def main():
    backend.DR=DR
    info=install()
    protocol=design()
    save(OUT/"geometry.json",info)
    checked(torch.cuda.is_available(),"Requires CUDA")
    runner=None
    for tag,seed in SEEDS.items():
        path=OUT/(tag+".npz")
        log=path.with_suffix(".json")
        if log.exists():
            checked(read(log)["protocol"]==protocol and read(log)["digest"]==digest(path),"Raw archive changed")
            continue
        checked(not path.exists(),"Incomplete archive")
        start=monotonic()
        if runner is None:
            free=torch.cuda.mem_get_info()[0]//2**20
            checked(N<=480 and free>2300,"Insufficient free memory")
            print("GPU",torch.cuda.get_device_name(),"free MiB",free,"batch",N,flush=True)
            runner=G11(N,shared_localization=True)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            data=runner.collect(tag,seed)
        np.savez_compressed(path,**data)
        record=dict(tag=tag,seed=seed,protocol=protocol,digest=digest(path),seconds=round(monotonic()-start,2),
                    device=torch.cuda.get_device_name(),torch_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
                    warp_high_mib=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2))
        save(log,record)
        print(record,flush=True)


if __name__=="__main__":
    main()
