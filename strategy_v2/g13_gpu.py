"""G13 locked same-snapshot CUDA comparison. Use g13_run as the entry point."""
from hashlib import sha256
from time import monotonic
import numpy as np
import torch
import warp as wp
import strategy_v2.g9_gpu as backend
from strategy_v2.g13_plan import (N,SEEDS,EXTRA,SHAPE,LAYOUTS,DR,ARMS,RIVALS_,END,RECORD,FORK,SKILL,
                            checked,save,read,digest,design,folder)
from strategy_v2.g13_policy import gate,VisionPrefix
from strategy_v2.match_runner import _merge_decisions,build_obs_gpu
from strategy_v2.g7_options import local
from strategy_v2.results.g11_audit.mirror import flipped_reset
from strategy_v2.mini_geometry import install,check_model


class G13(backend.GoldBranches):
    def request(self,mask,choice):
        if not mask.any():
            return
        take=torch.as_tensor(mask,dtype=torch.bool,device=self.device)
        slot=(self.idx[take],self.side[take])
        proposed=torch.as_tensor(choice,dtype=torch.int32,device=self.device)
        wp.to_torch(self._chosen_buf)[slot]=proposed[take]
        wp.to_torch(self._switch_buf)[slot]=1

    def tick(self, t, arm=None):
        a, b, sw = self.arena, self.skills, self.switcher
        cars, dets, _, _ = a.observe()
        a.cmd.zero_()
        tracks, sums = self.belief.update(cars, dets, a.ticks, a.active)
        post, kin = self.opp_model.update(cars, sums, a.active)
        b.evaluate(cars, tracks, sums, kin, a.ticks, a.active, golden=True)
        sw.select(a.active, a.ticks, True, sums, post, b)
        macro = t % 2 == 0
        if macro:
            build_obs_gpu(cars, sums, post, kin, b, a.ticks, True, self.obs_gpu, self.mask_gpu)
            self.decisions.clear()
            for model, slots, h in self.nets:
                sk, tm, _, _, _, hnew = model.act(wp.to_torch(self.obs_gpu)[slots],
                    wp.to_torch(self.mask_gpu)[slots], h, deterministic=True)
                h.copy_(hnew)
                self.decisions.append((slots, sk.int(), tm.int()))
        _merge_decisions(wp.to_torch(self._chosen_buf), wp.to_torch(self._switch_buf),
                         wp.to_torch(sw.chosen_skill), wp.to_torch(sw.do_switch), self.decisions, macro)
        slot=self.slot
        if RECORD-4<=t<=END:
            car=wp.to_torch(cars)[slot].cpu().numpy()
            self.pose[t]=car[:,:2].copy()
        active=None
        if RECORD<=t<=END:
            active=wp.to_torch(a.active).bool().cpu().numpy().copy()
            kin0,tr,sk0,meta=(wp.to_torch(z)[slot].cpu().numpy() for z in (kin,tracks,b.exec_skill,b.exec_meta))
            x0=local(car,kin0,tr,self.s,self.pose[t-4],sk0,meta)
            x0[~active]=0.
            # Retain the final substep's MuJoCo contact records for labels only.
            if t==self.start_tick:
                qpos,contact,pressure=self.prior
            else:
                qpos,contact,pressure=self.truth()
            action=np.zeros(self.n,np.int8)
        if t==self.start_tick and self.fork_x is not None:
            checked(np.array_equal(x0,self.fork_x),"Pre-branch changed")
        if t in (20,24):
            ids=np.array([0,2,10])
            aff=wp.to_torch(b.best_aff)[slot].cpu().numpy()[:,ids,:]
            eta=np.where(aff[:,:,0]>.5,aff[:,:,4],1.e4)
            initial=wp.to_torch(self._chosen_buf)[slot].cpu().numpy()
            switch=wp.to_torch(self._switch_buf)[slot].cpu().numpy()
            self.state=np.column_stack([eta,sk0,initial,switch]).astype(np.float32)
            self.states[t]=self.state.copy()
            if self.prefix is not None:
                history=np.stack([self.rec[j][1] for j in range(t-5,t)]+[x0],axis=1)
                frames=np.stack([self.rec[j][7] for j in range(t-5,t)]+[tr[:,:,:6]],axis=1)
                cmds=np.stack([self.rec[j][2][:,0] for j in range(t-5,t)],axis=1)
                take,skill,_=self.prefix.advise(t,history,frames,cmds,self.s,self.state,active,self.previously)
                self.request(take,skill)
                self.previously|=take
                action[take]=1
        if t==FORK:
            legal=wp.to_torch(b.best_aff)[slot][:,SKILL].cpu().numpy().copy()
            mask=wp.to_torch(self.mask_gpu)[slot][:,SKILL].cpu().numpy()
            chosen=wp.to_torch(self._chosen_buf)[slot].cpu().numpy()
            switch=wp.to_torch(self._switch_buf)[slot].cpu().numpy()
            self.proposal=np.column_stack((legal[:,0],mask,sk0,chosen,switch)).astype(np.float32)
            feasible=legal[:,0]>.5
            legal[~feasible]=0.
            self.legal_aff=legal
            self.route=wp.to_torch(b.best_route)[slot][:,SKILL].cpu().numpy().copy()
            self.route[~feasible]=0.
            self.signals=gate(t,x0,tr[:,:,:6],self.s,active,self.proposal)
            if arm=="spoil":
                on=self.signals[:,-1]
                self.request(on,np.full(N,SKILL))
                action[on]=2
        if t in EXTRA:
            actual=a.active.numpy().astype(bool).copy()
            pose=a.data.qpos.numpy().copy()
            pose[~actual]=0.
        b.execute(cars,kin,a.ticks,a.active,self._v2_mask_buf,self._chosen_buf,self._switch_buf,a.cmd)
        if RECORD<=t<=END or t in EXTRA:
            cmd=a.cmd.numpy().reshape(self.n,2,2)
            ix=(self.num[:,None],np.stack([self.s,1-self.s],1))
            cmd=cmd[ix].copy()
            skill=b.exec_skill.numpy()[ix].copy()
            if t in EXTRA:
                cmd[~actual]=0.
                skill[~actual]=-1
                self.extra[t]=actual,pose,cmd,skill
            else:
                cmd[~active]=0.
                skill[~active]=-1
                self.rec[t]=(active,x0,cmd,skill,action,qpos,contact,tr[:,:,:6].copy(),pressure)
                if t==FORK:
                    checked((skill[action==2,0]==SKILL).all(),"Legal intervention not committed")
        a.step()

    @torch.no_grad()
    def collect(self,tag,seed0,base):
        domain,transform=tag.split("_")
        self.prepare(seed0,domain=="random")
        self.extra={}
        self.previously=np.zeros(N,bool)
        self.prefix=VisionPrefix() if base=="vision" else None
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
        for t in range(FORK):
            self.tick(t)
        checked([a.model.geom(k+"_plate").id for k in ("red","white")]==[4,5],"Car geom order")
        checked([a.model.geom(f"d{i}").id for i in range(32)]==list(range(6,38)),"Piece geom order")
        checked(int(a.model.opt.cone)==0,"Only pyramidal contacts supported")
        snap=self.checkpoint()
        self.prior=self.truth()
        self.start_tick=FORK
        rows={}
        order=ARMS if domain=="main" else ARMS[::-1]
        for arm in order:
            self.restore(FORK,snap)
            h=sha256()
            for dst,_ in snap[0]:
                h.update(dst.numpy().tobytes())
            for dst,_ in snap[1]:
                h.update(dst.cpu().numpy().tobytes())
            for t in range(FORK,a.max_control_steps):
                self.tick(t,arm)
            if self.fork_x is None:
                self.fork_x=self.rec[FORK][1].copy()
            end=a.finish()
            r=rows[arm]={k:end[k].numpy().copy() for k in ("score","gold_time","winner","health","valid","foul_counts","settled_q","gold_mask")}
            r.update(prefix=h.hexdigest(),proposal=self.proposal.copy(),signals=self.signals.copy(),
                    route11=self.route.copy(),aff11=self.legal_aff.copy())
            for j,key in enumerate(("active","local","cmd","skills","override","qpos","contact","tracks","pressure")):
                r[key]=np.stack([self.rec[t][j] for t in range(RECORD,END+1)],1)
            for j,key in enumerate(("later_live","later_q","later_cmd","later_skill")):
                r[key]=np.stack([self.extra[t][j] for t in EXTRA],1)
            print(base,tag,arm,"valid",int(r["valid"].sum()),"signals",self.signals.sum(0).tolist(),flush=True)
        data={k:np.stack([rows[arm][k] for arm in ARMS]) for k in rows["baseline"]}
        checked(len(set(data["prefix"]))==1,"Checkpoint mismatch")
        checked((data["cmd"][:,:,:FORK-RECORD]==data["cmd"][:1,:,:FORK-RECORD]).all(),"Prefix action")
        checked((data["cmd"][:,:,FORK-RECORD,1]==data["cmd"][:1,:,FORK-RECORD,1]).all(),"Contemporaneous opponent change")
        data.update(state=np.stack([self.states[t] for t in (20,24)],1),base=np.array(base))
        data.update(colors=a._colors.numpy().copy(),dr=dr[0,:,0].copy(),sizes=sizes,board=a.seeds.numpy().copy(),trackers=a._lidar_mask.numpy().copy())
        data.update(values=v,q0=q,params=params,delay=delay,side=self.s.copy(),
                    opponent=np.arange(N)//(2*LAYOUTS),orientation=np.full(N,int(transform=="B")),
                    domain=np.full(N,int(domain=="random")))
        return data


def collect(base):
    OUT=folder(base)
    OUT.mkdir(exist_ok=True)
    backend.DR=DR
    protocol=design()
    checked(read(OUT.parent/"preflight.json")["protocol"]==protocol,"Run g13_run --prepare first")
    info=install()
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
            runner=G13(N,shared_localization=True)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            data=runner.collect(tag,seed,base)
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory(dir=OUT) as tmp:
            temp=Path(tmp)/path.name
            np.savez_compressed(temp,**data)
            checked(not path.exists(),"Archive unexpectedly exists")
            temp.rename(path)
        record=dict(base=base,tag=tag,seed=seed,protocol=protocol,digest=digest(path),seconds=round(monotonic()-start,2),
                    device=torch.cuda.get_device_name(),torch_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
                    warp_high_mib=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2))
        save(log,record)
        print(record,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",choices=("ppo","vision"),required=True)
    collect(parser.parse_args().base)
