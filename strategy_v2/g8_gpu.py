"""CUDA branch collection for 294 mm fixed-yaw cars. Run from project root."""
import argparse
from time import monotonic
from hashlib import sha256
import numpy as np
import torch
import warp as wp
from strategy_v2.mini_geometry import install,check_model
from strategy_v2.arena_v2 import DomainRandomizationConfig
from strategy_v2.exit_rollout import Branches
from strategy_v2.match_runner import _merge_decisions,build_obs_gpu
from strategy_v2.paired_review import MODELS
from strategy_v2.strategy_trials import RIVALS
from strategy_v2.g7_options import local
from strategy_v2.g8_design import FORK,RECORD,END,NAMES,FEATURES, OUT,SEEDS,DR,RIVALS_,LAYOUTS,N,plan
from strategy_v2.g6_data import save,read,digest,checked


class GoldBranches(Branches):
    def truth(self):
        a=self.arena
        d=a.data
        count=int(d.nacon.numpy().reshape(-1)[0])
        g=d.contact.geom.numpy()[:count]
        w=d.contact.worldid.numpy()[:count]
        dist=d.contact.dist.numpy()[:count]
        low,high=g.min(1),g.max(1)
        contact=np.zeros((self.n,2,32),bool)
        k=(low>=4)&(low<=5)&(high>=6)&(high<38)&(dist<=0.)
        contact[w[k],low[k]-4,high[k]-6]=True
        return d.qpos.numpy().copy(),contact

    def prepare(self, seed0, dr):
        seeds, roles, slots = [], [], {}
        for opp in RIVALS_:
            for seed in range(seed0, seed0 + LAYOUTS):
                for s in (0, 1):
                    pair = ["nn:" + str(MODELS["ppo"]), RIVALS[opp]][::1-2*s]
                    for j, name in enumerate(pair):
                        if name.startswith("nn:"):
                            slots.setdefault(name[3:], []).append((len(seeds), j))
                            pair[j] = None
                    roles.append(tuple(pair))
                    seeds.append(seed)
        self.arena.reset(seeds, golden=True, lidar_opponent=False,
                         dr_config=DomainRandomizationConfig() if dr else None, dr_seed=DR)
        self.belief.reset()
        self.opp_model.reset()
        self.skills.reset()
        self.switcher.configure(roles)
        self._v2_mask_buf.fill_(1)
        self.nets = [(self._get_nn(key), tuple(torch.tensor(idx, device=self.device).T.unbind()),
                      self._get_nn(key).init_hidden(len(idx), device=self.device)) for key, idx in slots.items()]
        self.decisions = []
        self.mem = wp.zeros((self.n, 2), dtype=float, device=self.dev)
        self.x = wp.zeros((self.n, len(FEATURES)), dtype=float, device=self.dev)
        self.allowed = wp.zeros(self.n, dtype=int, device=self.dev)
        self.flags = wp.zeros((self.n, 2), dtype=float, device=self.dev)
        self.idx = torch.arange(self.n, device=self.device)
        self.side = self.idx % 2
        self.pose={}
        self.rec={}
        self.fork_x=None
        self.prior=None
        self.slot = (self.idx, self.side)
        self.order=torch.stack([self.side,1-self.side],1)
        self.num=np.arange(self.n)
        self.s=self.num%2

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
            if t!=FORK:
                qpos,contact=self.truth()
            else:
                qpos,contact=self.prior
            action=np.zeros(self.n,np.int8)
        if t==FORK:
            if self.fork_x is None:
                self.fork_x=x0.copy()
            checked(np.array_equal(self.fork_x,x0),"Inconsistent fork")
            ids=np.array([0,2,10])
            aff=wp.to_torch(b.best_aff)[slot].cpu().numpy()[:,ids,:]
            eta=np.where(aff[:,:,0]>.5,aff[:,:,4],1.e4)
            initial=wp.to_torch(self._chosen_buf)[slot].cpu().numpy()
            switch=wp.to_torch(self._switch_buf)[slot].cpu().numpy()
            self.state=np.column_stack([eta,sk0,initial,switch]).astype(np.float32)
            if arm=="race":
                on=(eta.min(1)<1.e4)&active
                who=ids[eta.argmin(1)]
                action[on]=1
                cmd0=wp.to_torch(self._chosen_buf)
                sw0=wp.to_torch(self._switch_buf)
                cmd0[slot]=torch.where(torch.as_tensor(on,device=self.device),torch.as_tensor(who,device=self.device),cmd0[slot]).int()
                sw0[slot]=torch.where(torch.as_tensor(on,device=self.device),1,sw0[slot]).int()
        if arm=="hold" and FORK<=t<FORK+8:
            on=(sk0>=0)&active
            action[on]=2
            sw0=wp.to_torch(self._switch_buf)
            sw0[slot]=torch.where(torch.as_tensor(on,device=self.device),0,sw0[slot]).int()
        b.execute(cars, kin, a.ticks, a.active, self._v2_mask_buf, self._chosen_buf, self._switch_buf, a.cmd)
        if RECORD<=t<=END:
            cmd=a.cmd.numpy().reshape(self.n,2,2)
            ix=(self.num[:,None],np.stack([self.s,1-self.s],1))
            cmd=cmd[ix].copy()
            skill=b.exec_skill.numpy()[ix].copy()
            cmd[~active]=0.
            skill[~active]=-1
            self.rec[t]=(active,x0,cmd,skill,action,qpos,contact,tr[:,:,:6].copy())
        a.step()

    @torch.no_grad()
    def collect(self,tag,seed0):
        self.prepare(seed0,tag.endswith("_dr"))
        a=self.arena
        checked(not a._lidar_mask.numpy().any(),"Tracker mismatch")
        checked(a.max_control_steps==400 and a.golden,"Wrong period")
        check_model(a.model)
        sizes=np.stack([a.model.geom(k+"_plate").size[:2] for k in ("red","white")])*2000.
        checked(np.allclose(sizes,294.,atol=.0001),"Incorrect car geometry")
        dr=a.dr_params.numpy().reshape(len(RIVALS_),LAYOUTS,2,-1)
        checked((dr==dr[:1,:,:1]).all(),"Domain randomization mismatch")
        for t in range(FORK):
            self.tick(t)
        checked([a.model.geom(k+"_plate").id for k in ("red","white")]==[4,5],"Car geom order")
        checked([a.model.geom(f"d{i}").id for i in range(32)]==list(range(6,38)),"Piece geom order")
        self.prior=self.truth()
        snap=self.checkpoint()
        rows={}
        order=NAMES if not tag.endswith("_dr") else NAMES[::-1]
        for arm in order:
            self.restore(FORK,snap)
            h=sha256()
            for dst,_ in snap[0]:
                h.update(dst.numpy().tobytes())
            for dst,_ in snap[1]:
                h.update(dst.cpu().numpy().tobytes())
            for t in range(FORK,a.max_control_steps):
                self.tick(t,arm)
            end=a.finish()
            r=rows[arm]={k:end[k].numpy().copy() for k in ("score","gold_time","winner","health","valid","foul_counts")}
            r["prefix"]=h.hexdigest()
            r["state"]=self.state.copy()
            for j,key in enumerate(("active","local","cmd","skills","override","qpos","contact","tracks")):
                r[key]=np.stack([self.rec[t][j] for t in range(RECORD,END+1)],1)
            print(tag,arm,"valid",int(r["valid"].sum()),"overrides",int((r["override"]>0).any(1).sum()),flush=True)
        data={k:np.stack([rows[arm][k] for arm in NAMES]) for k in rows["ppo"]}
        checked(len(set(data["prefix"]))==1,"Checkpoint mismatch")
        checked(np.array_equal(data["cmd"][:, :,FORK-RECORD,1],np.broadcast_to(data["cmd"][0,:,FORK-RECORD,1],(4,N,2))),"First opponent command")
        data.update(colors=a._colors.numpy().copy(),dr=dr[0,:,0].copy(),sizes=sizes,board=a.seeds.numpy().copy(),trackers=a._lidar_mask.numpy().copy())
        return data


def main(stage):
    info=install()
    protocol=plan()
    save(OUT/"geometry.json",info)
    checked(torch.cuda.is_available(),"Requires CUDA")
    runner=None
    for tag,seed in SEEDS.items():
        if stage!="all" and not tag.startswith(stage):
            continue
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
            runner=GoldBranches(N,shared_localization=True)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            data=runner.collect(tag,seed)
        np.savez_compressed(path,**data)
        record=dict(tag=tag,seed=seed,protocol=protocol,digest=digest(path),seconds=round(monotonic()-start,2),
                    device=torch.cuda.get_device_name(),torch_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
                    warp_high_mib=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2))
        save(log,record)
        print(record,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--stage",choices=["train","test","all"],default="all")
    main(cli.parse_args().stage)
