"""CUDA confirmation. At 3.00 s choose from the current camera before applying a new command."""
from hashlib import sha256
from time import monotonic
from datetime import datetime,time
import argparse
import numpy as np
import torch
import warp as wp
from strategy_v2.g8_gpu import GoldBranches,install,check_model
from strategy_v2.g8_design import OUT,N,FORK,RECORD,END,HISTORY,LAYOUTS,RIVALS_,checked,digest,read,save
from strategy_v2.g8_confirm import CONF,SEEDS,ARMS,protocol
from strategy_v2.g8_inputs import vision,decision
from strategy_v2.g8_live import read_model,predict


class Confirm(GoldBranches):
    def tick(self,t,arm=None):
        if t!=FORK:
            return super().tick(t,arm)
        run=self.skills.execute
        def live(*args):
            previous=[vision(self.rec[k][1],self.rec[k][7],self.s) for k in HISTORY[:2]]
            tr=wp.to_torch(self.belief.tracks)[self.slot].cpu().numpy()
            current=vision(self.fork_x,tr,self.s)
            frames=np.stack(previous+[current],1)
            x,ok,fast=decision(frames,self.state)
            gain=predict(x,self.gate)[:,0]
            ask=ok[:,0]&(gain>float(self.gate["gate"]))&self.arena.active.numpy().astype(bool)
            self.info=(frames,gain,ask,fast)
            if arm=="model":
                slot=self.slot
                chosen=wp.to_torch(self._chosen_buf)
                switch=wp.to_torch(self._switch_buf)
                on=torch.as_tensor(ask,device=self.device)
                chosen[slot]=torch.where(on,torch.as_tensor(fast,device=self.device),chosen[slot]).int()
                switch[slot]=torch.where(on,1,switch[slot]).int()
            return run(*args)
        self.skills.execute=live
        try:
            super().tick(t,arm)
        finally:
            self.skills.execute=run

    @torch.no_grad()
    def trial(self,tag,seed):
        self.gate=read_model(OUT/"gate.npz")
        self.prepare(seed,tag.endswith("_dr"))
        a=self.arena
        check_model(a.model)
        checked(not a._lidar_mask.numpy().any() and a.golden and a.max_control_steps==400,"Config mismatch")
        dr=a.dr_params.numpy().reshape(len(RIVALS_),LAYOUTS,2,-1)
        checked((dr==dr[:1,:,:1]).all(),"Domain mismatch")
        for t in range(FORK):
            self.tick(t)
        self.prior=self.truth()
        snapshot=self.checkpoint()
        rows={}
        for arm in (ARMS[::-1] if tag.endswith("_dr") else ARMS):
            self.restore(FORK,snapshot)
            h=sha256()
            for dst,_ in snapshot[0]:
                h.update(dst.numpy().tobytes())
            for dst,_ in snapshot[1]:
                h.update(dst.cpu().numpy().tobytes())
            for t in range(FORK,a.max_control_steps):
                self.tick(t,arm)
            end=a.finish()
            row=rows[arm]={k:end[k].numpy().copy() for k in ("winner","score","valid","health","gold_time","foul_counts")}
            row["prefix"]=h.hexdigest()
            row["state"]=self.state.copy()
            for k,v in zip(("frames","gain","ask","fast"),self.info):
                row[k]=v
            for j,key in enumerate(("active","local","cmd","skills","override","qpos","contact","tracks")):
                ticks=HISTORY if key=="tracks" else range(RECORD,END+1)
                if key!="override":
                    row[key]=np.stack([self.rec[t][j] for t in ticks],1)
            print(tag,arm,int(row["valid"].sum()),int(row["ask"].sum()),flush=True)
        d={key:np.stack([rows[k][key] for k in ARMS]) for key in rows["ppo"]}
        checked(len(set(d["prefix"]))==1 and (d["frames"]==d["frames"][:1]).all(),"Restored frame mismatch")
        d.update(board=a.seeds.numpy().copy(),colors=a._colors.numpy().copy(),trackers=a._lidar_mask.numpy().copy(),dr=dr[0,:,0].copy())
        return d


def main(deadline):
    info=install()
    checked(info==read(OUT/"geometry.json"),"Geometry mismatch")
    signature=protocol()
    runner=None
    for tag,seed in SEEDS.items():
        file=CONF/(tag+".npz")
        meta=file.with_suffix(".json")
        if meta.exists():
            checked(read(meta)["digest"]==digest(file),"Changed raw file")
            continue
        if deadline and datetime.now().time()>=time(12,8,50):
            print("GPU handover cutoff reached")
            return
        t0=monotonic()
        if runner is None:
            checked(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>2300*2**20,"Need GPU memory")
            runner=Confirm(N,shared_localization=True)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            data=runner.trial(tag,seed)
        np.savez_compressed(file,**data)
        row=dict(device=torch.cuda.get_device_name(),protocol=signature,tag=tag,seed=seed,digest=digest(file),
            torch_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
            warp_high_mib=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2),seconds=round(monotonic()-t0,2))
        save(meta,row)
        print(row,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--handover",action="store_true")
    main(cli.parse_args().handover)
