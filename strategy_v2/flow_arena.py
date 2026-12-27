"""Local-sensor, closed-loop CUDA data collection and policy execution."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch
import warp as wp

from strategy_v2.exit_rollout import Branches
from strategy_v2.flow_features import C, D, encode
from strategy_v2.flow_motion import _steer
from strategy_v2.match_runner import _merge_decisions, build_obs_gpu
from strategy_v2.paired_review import ROOT, protocol, save

OUT = ROOT / "results" / "flow"
T = 400
TRAIN = {"train_a": (11010000, False), "train_b": (11020000, True),
         "train_c": (11030000, True), "validation": (11040000, False)}
RIVALS = ["buzzer", "br3", "ppo", "raid", "br2", "shadow", "mirror", "defender"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(args, sources):
    config = protocol()
    config.update(first_seed=args.seed, layouts=args.layouts, dr=args.dr, opponents=args.opponents,
                  sensors="Shared localization, candidate velocity from LiDAR position differences",
                  models=["br2", "flow"], order="opponent, layout, candidate red then white",
                  primary="future measurements" if not hasattr(args, "arms") else "paired points")
    for name in ("flow_features", "flow_motion", "flow_arena", "closing", "exit_rollout", "strategy_trials", *sources):
        config["sha256"]["strategy_v2/"+name+".py"] = digest(ROOT/(name+".py"))
    return config


class FlowArena(Branches):
    def init(self, args):
        self.prepare(args)
        self.slots = (self.idx, self.side)
        self.intent = wp.zeros(self.n, dtype=int, device=self.dev)
        self.last = wp.zeros_like(self.intent)
        self.plan = wp.to_torch(self.intent)
        self.prev = wp.to_torch(self.last)
        self.age = self.plan.new_zeros(self.n, dtype=torch.float32)
        self.cmd = self.age.new_zeros(self.n, 2)
        self.last_xy = torch.zeros_like(self.cmd)
        self.last_seen = torch.full_like(self.idx, -20)
        self.velocity = torch.zeros_like(self.cmd)
        self._cam = torch.zeros_like(self.age, dtype=torch.bool)
        self.trace = {}
        for key, shape, dtype in (("pieces",(32,D),torch.float16), ("context",(C,),torch.float16),
                                  ("action",(),torch.int32), ("measure",(5,),torch.float32),
                                  ("pose",(2,),torch.float32), ("motion",(2,),torch.float32),
                                  ("skill",(),torch.int32)):
            self.trace[key] = torch.empty((T,self.n,*shape), device=self.device, dtype=dtype)
        # Keep the configured opponent profile. Control our bank in the new controller.
        wp.to_torch(self.skills.profile)[self.slots] = 0

    def tick(self, t, controller):
        a, b, sw = self.arena, self.skills, self.switcher
        cars, dets, _, _ = a.observe()
        a.cmd.zero_()
        live = wp.to_torch(cars)
        xy = live[self.slots][:, 2:4]
        # Remove privileged simulated velocity from our sensor stream.
        seen = (live[self.idx,self.side,6] > .5)
        gap = t-self.last_seen
        speed = .55*(xy-self.last_xy)/(.15*gap[:,None]) + .45*self.velocity
        speed = torch.where((gap<=8)[:,None], speed.clamp(-900,900), 0.)
        self.velocity = torch.where(seen[:,None], speed, self.velocity)
        self.last_xy = torch.where(seen[:,None], xy, self.last_xy)
        self.last_seen = torch.where(seen, t, self.last_seen)
        live[self.idx, self.side, 4:6] = torch.where(seen[:,None], speed, 0.)
        tracks, sums = self.belief.update(cars, dets, a.ticks, a.active)
        post, kin = self.opp_model.update(cars, sums, a.active)
        b.evaluate(cars, tracks, sums, kin, a.ticks, a.active, golden=False)
        sw.select(a.active, a.ticks, False, sums, post, b)
        macro = t % 2 == 0
        if macro:
            build_obs_gpu(cars, sums, post, kin, b, a.ticks, False, self.obs_gpu, self.mask_gpu)
            self.decisions.clear()
            for model, slots, h in self.nets:
                sk, tm, _, _, _, hnew = model.act(wp.to_torch(self.obs_gpu)[slots],
                    wp.to_torch(self.mask_gpu)[slots], h, deterministic=True)
                h.copy_(hnew)
                self.decisions.append((slots, sk.int(), tm.int()))
        _merge_decisions(wp.to_torch(self._chosen_buf), wp.to_torch(self._switch_buf),
                         wp.to_torch(sw.chosen_skill), wp.to_torch(sw.do_switch), self.decisions, macro)
        car, k = live[self.slots], wp.to_torch(kin)[self.slots]
        self.prev.copy_(self.plan)
        inputs = None
        if macro:
            self._cam.fill_(t == 0 or (t*3)//4 != ((t-1)*3)//4)
            inputs = encode(torch, wp.to_torch(tracks)[self.slots], wp.to_torch(self.obs_gpu)[self.slots],
                            wp.to_torch(b.best_route)[self.slots], car, k, self.side, self.prev,
                            self.age, self.cmd, self._cam)
            i = t//2
            self.trace["pieces"][i].copy_(inputs[0])
            self.trace["context"][i].copy_(inputs[1])
            self.trace["pose"][i].copy_(car[:, :2])
            # Labels are segregated from both the encoder and controller.
            m = self.trace["measure"][i]
            m[:, :2] = wp.to_torch(a.live_score).gather(1,self.order)
            m[:, 2] = wp.to_torch(a.foul_counts)[self.slots].sum(1)
            m[:, 3] = (1500.+(1.-2.*self.side)*(car[:,2]-1500.))/3000.
            m[:, 4] = (car[:,3]-1000.)/1000.
        choice = controller(t, inputs, car, k, wp.to_torch(sums)[self.slots],
                            self.prev, self.age, self.side)
        self.plan.copy_(choice)
        self.age = torch.where(self.prev != self.plan, 0., self.age)+.15
        wp.launch(_steer, self.n, [cars, kin, t*.15, self.intent, self.last, b.exec_skill, b.exec_phase,
                  b.exec_meta, b.exec_stall, b.best_aff, b.best_route, b.best_pphase,
                  self._chosen_buf, self._switch_buf], device=self.dev)
        b.execute(cars, kin, a.ticks, a.active, self._v2_mask_buf, self._chosen_buf, self._switch_buf, a.cmd)
        command = wp.to_torch(a.cmd).view(self.n,2,2)
        self.cmd = torch.where((self.plan==1)[:,None], 0., command[self.slots])
        command[self.slots] = self.cmd
        if macro:
            self.trace["action"][i].copy_(self.plan)
            self.trace["motion"][i].copy_(self.cmd)
            self.trace["skill"][i].copy_(wp.to_torch(b.exec_skill)[self.slots])
        a.step()


class Explore:
    """Randomized persistent options. Do not train on the action as an expert label."""
    def __init__(self, n, seed, device):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.noise = torch.rand((T,n,3), device=device, generator=gen)
        self.next = torch.randint(12, 42, (n,), generator=gen, device=device)
        self.lock = torch.randint(0, 5, (n,), generator=gen, device=device)==0

    def __call__(self, t, inputs, car, k, sums, prev, age, side):
        if inputs is None:
            return prev
        i = t//2
        depth = 1500.+(1.-2.*side)*(car[:,0]-1500.)
        near = (depth < 510.) & ((car[:,1]-1000.).abs() < 265.)
        bank = near & (sums[:,0] >= 3.) & (t>=80)
        u,v,z = self.noise[i].unbind(1)
        choose = ((i >= self.next) & ~self.lock) | (bank & (prev != 1) & (z < .48) & (age>1.8))
        # Allocate randomized trials to BR2, wait, return, scan, raid and score.
        pick = (u*6).int()
        pick = torch.where((pick==1) & ~near, 0, pick)
        pick = torch.where((pick==3) & (depth>1450.), 5, pick)
        pick = torch.where(bank & (prev!=1) & (z<.48), 1, pick)
        self.next = torch.where(choose, i+32+(v*15).long(),self.next)
        return torch.where(choose,pick,prev)


@torch.no_grad()
def collect(args):
    n = args.layouts * 2 * len(args.opponents)
    folder = args.root/args.split
    if (folder/"data.pt").exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    start = monotonic()
    runner = FlowArena(n,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
        runner.init(args)
        policy = Explore(n,args.seed,runner.device)
        for t in range(T*2):
            runner.tick(t,policy)
        runner.arena.finish()
        valid = wp.to_torch(runner.arena.valid).bool()
        trace = {k:v[:,valid].contiguous() for k,v in runner.trace.items()}
        if not all(bool(v.isfinite().all()) for v in trace.values()):
            raise ValueError("nonfinite observation")
        counts = torch.bincount(trace["action"].long().flatten(), minlength=6).tolist()
        torch.save({k:v.cpu() for k,v in trace.items()},folder/"data.pt")
    config = manifest(args, [])
    config.update(counts=counts, valid=int(valid.sum()), data_sha256=digest(folder/"data.pt"))
    save(folder/"manifest.json", config)
    print(args.split, counts, int(valid.sum()), round(monotonic()-start,2), "s", flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=TRAIN,nargs="+")
    p.add_argument("--root",type=Path,default=OUT)
    a=p.parse_args()
    for name in a.split:
        seed, dr = TRAIN[name]
        collect(argparse.Namespace(split=name,root=a.root,dr=dr,seed=seed,layouts=8 if name=="validation" else 16,
                                   opponents=RIVALS))
