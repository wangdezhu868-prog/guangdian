"""Gold same-state test. Reuse the project's Branches checkpoint and G5 option."""
from time import monotonic
from hashlib import sha256
import numpy as np
import torch
import warp as wp
from strategy_v2.arena_v2 import DomainRandomizationConfig
from strategy_v2.exit_rollout import Branches
from strategy_v2.match_runner import _merge_decisions, build_obs_gpu
from strategy_v2.paired_review import MODELS
from strategy_v2.strategy_trials import RIVALS
from strategy_v2.g5_option import FEATURES, START, STOP, observe, route
from strategy_v2.g6_route import recommendation
from strategy_v2.g6_live import PATH, params
from strategy_v2.g6_trial import trial_plan, TRIAL, SEEDS, DR, RIVALS_, LAYOUTS, ARMS, validate
from strategy_v2.g6_data import save, checked, digest


class Fork(Branches):
    def prepare(self, seed0, dr, params0):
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
        self.params = params0
        self.slot = (self.idx, self.side)
        self.log = torch.zeros((self.n, STOP-START+1),device=self.device,dtype=torch.int32)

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
        if t==START-4:
            wp.to_torch(self.mem).copy_(wp.to_torch(cars)[slot][:,:2])
        if START<=t<=STOP:
            car,opp=wp.to_torch(cars)[slot],wp.to_torch(kin)[slot]
            valid=wp.to_torch(a.active).bool()
            start=None
            if t==START:
                x=observe(*(q.cpu().numpy() for q in (car,opp,wp.to_torch(tracks)[slot],self.side,
                          wp.to_torch(self.mem),wp.to_torch(b.exec_skill)[slot],wp.to_torch(b.exec_meta)[slot])))
                alive=valid.cpu().numpy()
                x=np.where(alive[:,None],x,0.)
                use,margin=recommendation(x,self.params)
                request=use & alive
                self.context=dict(x=x.tolist(),alive=alive.tolist(),request=request.tolist(),margin=margin.tolist())
                start=torch.as_tensor(request & (arm=="gate"),device=self.device)
            on,release,x,y=route(torch,t,car,opp,self.side,wp.to_torch(self.flags),start)
            on &= valid
            release &= valid
            self.log[:,t-START]=on.int()-release.int()
            def set_if(a,branch,test,value):
                arr=wp.to_torch(a)
                dest=arr[branch]
                arr[branch]=torch.where(test.view(-1,*([1]*(dest.ndim-1))),value,dest).to(dest.dtype)
            set_if(b.exec_skill,slot,release,-1)
            set_if(b.exec_phase,slot,release,6)
            set_if(b.exec_meta,slot,release,0.)
            set_if(b.best_aff,(*slot,10,0),on,1.)
            set_if(b.best_aff,(*slot,10,4),on,1.5)
            set_if(b.best_route,(*slot,10),on,torch.stack((x,y),1).repeat(1,6))
            set_if(b.best_pphase,(*slot,10),on,3)
            set_if(self._chosen_buf,slot,on,10)
            set_if(self._switch_buf,slot,on,1)
        b.execute(cars, kin, a.ticks, a.active, self._v2_mask_buf, self._chosen_buf, self._switch_buf, a.cmd)
        if t==START:
            self.first=a.cmd.numpy().reshape(self.n,2,2).tolist()
        a.step()

    @torch.no_grad()
    def branch(self,tag,seed0):
        self.prepare(seed0,tag=='dr',params(PATH))
        a=self.arena
        checked(not a._lidar_mask.numpy().any(),"Tracker mismatch")
        dr=a.dr_params.numpy().reshape(len(RIVALS_),LAYOUTS,2,-1)
        checked((dr==dr[:1,:,:1]).all(),"Randomization mismatch")
        for t in range(START):
            self.tick(t)
        snapshot=self.checkpoint()
        result=dict(seed=seed0,dr_seed=DR,tag=tag,tracker_count=0,device=torch.cuda.get_device_name(),
                    dr=dr[0,:,0].tolist(),arms={},protocol=digest(TRIAL/"plan.json"))
        for arm in (ARMS if tag=="standard" else ("gate","ppo","repeat")):
            self.restore(START,snapshot)
            self.log.zero_()
            # Check all copied arrays and hidden states before reading the first new frame.
            h=sha256()
            for dst,src in snapshot[0]:
                h.update(dst.numpy().tobytes())
            for dst,src in snapshot[1]:
                h.update(dst.cpu().numpy().tobytes())
            prefix=h.hexdigest()
            self.tick(START,arm)
            checked(result.setdefault("context",self.context)==self.context,"Restored frame changed")
            for t in range(START+1,a.max_control_steps):
                self.tick(t,arm)
            end=a.finish()
            row={k:end[k].numpy().tolist() for k in ("score","gold_time","winner","health","valid","foul_counts")}
            row.update(prefix=prefix,cmd=self.first,trace=self.log.cpu().tolist())
            result["arms"][arm]=row
            print(tag,arm,"valid",sum(row["valid"]),"gate",sum(self.context["request"]),flush=True)
        return result


def main():
    trial_plan()
    checked(torch.cuda.is_available(),"Need CUDA")
    runner=None
    n=len(RIVALS_)*LAYOUTS*2
    for tag,seed0 in SEEDS.items():
        path=TRIAL/(tag+".json")
        if path.exists():
            from strategy_v2.g6_data import read
            validate(read(path),tag)
            continue
        t0=monotonic()
        if runner is None:
            free=torch.cuda.mem_get_info()[0]//2**20
            checked(n<=480 and free>3000,"Insufficient free memory or large batch")
            print("GPU",torch.cuda.get_device_name(),"free MiB",free,"batch",n,flush=True)
            runner=Fork(n,shared_localization=True)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            raw=runner.branch(tag,seed0)
        raw.update(seconds=round(monotonic()-t0,2),torch_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
                   warp_high_mib=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2) if hasattr(wp,"get_mempool_used_mem_high") else None)
        validate(raw,tag)
        save(path,raw)
        print(tag,raw["seconds"],"s",raw["torch_reserved_mib"],raw["warp_high_mib"],flush=True)


if __name__=="__main__":
    main()
