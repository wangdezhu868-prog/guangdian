"""GPU gold self-play for the 294 mm Mini. Fixed final PPO update, no evaluation in training."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from strategy_v2.mini_motion import apply_motion

ROOT = Path(__file__).resolve().parent
BASE = 68200000
UPDATES = 16
WORLDS = 256
LIMIT = .65
LR = .0001


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def masks(sides, names):
    """Live-policy peers share both camera and wheels. Old opponents retain their advantages."""
    sides = np.asarray(sides)
    if sides.shape != (len(names),) or not np.isin(sides,[0,1]).all():
        raise ValueError("learner seats")
    selfplay = np.asarray(names) == "self_play"
    wheels = (np.arange(2)[None,:] == sides[:,None]) | selfplay[:,None]
    return wheels.astype(np.int32), [tuple(row) for row in (~wheels).tolist()]


class Sampler:
    """Observe the existing trainer's one assignment draw without duplicating its RNG."""
    def __init__(self,rng):
        self.raw = rng
        self.names = None

    def choice(self,*args,**kwargs):
        if self.names is not None:
            raise RuntimeError("unexpected second opponent draw")
        self.names = self.raw.choice(*args,**kwargs)
        return self.names

    def shuffle(self,*args,**kwargs):
        return self.raw.shuffle(*args,**kwargs)


class Batch:
    def __init__(self,arena,learner,sampler,stack):
        self.base, self.learner, self.sample, self.stack = arena, learner, sampler, stack

    def __getattr__(self,name):
        return getattr(self.base,name)

    def reset(self,seeds,*,golden,lidar_opponent,**kwargs):
        if not golden or lidar_opponent or self.sample.names is None:
            raise ValueError("only camera gold")
        seats = self.learner.numpy()
        wheels, sensors = masks(seats,self.sample.names)
        self.base.reset(seeds,golden=True,lidar_opponent=sensors,shared_localization=True,**kwargs)
        if not np.array_equal(self.base._lidar_mask.numpy(),1-wheels):
            raise ValueError("unexpected sensor allocation")
        self.stack.enter_context(apply_motion(self.base,wheels,LIMIT))
        return self


def train(dest,resume=False):
    if not torch.cuda.is_available():
        raise RuntimeError("requires CUDA")
    torch.set_num_threads(1)
    from strategy_v2.stable294_guarded import install, guard_layout
    engine = install()
    from strategy_v2.paired_review import MODELS, save
    from strategy_v2.policy_net import load_checkpoint, save_checkpoint, export_onnx
    from strategy_v2.ppo_hrl import PPORunner

    class Trainer(PPORunner):
        def _collect_episode_batch(self,policy,seeds,opponent_mixture,*,rng,**kw):
            sampled = Sampler(rng)
            arena = self.arena
            with ExitStack() as stack:
                self.arena = Batch(arena,self._learn_side_wp,sampled,stack)
                try:
                    batch, row = super()._collect_episode_batch(policy,seeds,opponent_mixture,
                        rng=sampled,self_play_policy=policy,**kw)
                finally:
                    self.arena = arena
            for role,(name,_) in zip(("mirror","old","raid"),opponent_mixture):
                row[role] = int((sampled.names == name).sum())
            if sum(row[k] for k in ("mirror","old","raid")) != self.n:
                raise ValueError("unexpected opponent assignment")
            row["active_macro_steps"] = int(batch["active"].sum().item())
            return batch, row

    mixture = [("self_play",.5),("nn:"+str(MODELS["ppo"]),.25),("v2_exile_raider",.25)]
    names = ("mini_league","mini_motion","ppo_hrl","arena_v2","policy_net","skills",
             "belief","hysteresis_switcher","legacy_adapter","obs_builder","opponent_model")
    sources = [ROOT/(k+".py") for k in names] + [MODELS["ppo"],ROOT.parent/"hardware_v3/electronics/chassis_link.py",
        ROOT.parent/"win_lab/device_arena.py",ROOT.parent/"win_lab/warp_match.py"]
    protocol = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), engine=engine,
        base=BASE,updates=UPDATES,nworld=WORLDS,lr=LR,dr_start_frac=.5,limit=LIMIT,
        seeds=[[BASE+1000*u, BASE+1000*u+WORLDS-1] for u in range(1,UPDATES+1)],
        opponents=dict(mirror=.5,old=.25,raid=.25), selection="fixed last update, no test-based selection",
        mirror="simulated cameras and identical Mini speed budgets, independent stochastic actors",
        rivals="unchanged simulated lidar and legacy motion", warm_start="ppo_generalist/policy_best.pt",
        sha256={p.relative_to(ROOT.parent).as_posix():digest(p) for p in sources})
    manifest = dest/"training.json"
    if resume:
        if not (dest/"policy_last.pt").is_file() or json.loads(manifest.read_text("utf8")) != protocol:
            raise ValueError("no matching checkpoint")
        if (dest/"trained.json").exists():
            raise ValueError("already complete")
    else:
        dest.mkdir(parents=True,exist_ok=False)
        save(manifest,protocol)
    runner=Trainer(nworld=WORLDS,lidar_opponent=False,lr=LR,minibatch_chunks=64)
    guard_layout(runner.arena)
    _,history=runner.train(dest,updates=UPDATES,opponent_mixture=mixture,init_checkpoint=MODELS["ppo"],
                           seed_base=BASE,dr_start_frac=.5,golden_every=1,save_every=1,bc_batches=0,resume=resume)
    model,meta=load_checkpoint(dest/"policy_last.pt")
    if (len(history)!=UPDATES or meta["update"]!=UPDATES or
        not all(row["golden"] for row in history) or
        not all(torch.isfinite(p).all().item() for p in model.parameters())):
        raise ValueError("invalid final update")
    candidate=dest/"mini_gold.pt"
    save_checkpoint(candidate,model,dict(update=UPDATES,manifest=digest(manifest)))
    onnx=export_onnx(model,dest/"mini_gold.onnx")
    summary={k:sum(row[k] for row in history) for k in ("valid","mirror","old","raid","active_macro_steps")}
    summary["hashes"]={p.name:digest(p) for p in (manifest,candidate,onnx,dest/"train_log.json")}
    save(dest/"trained.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--resume",action="store_true")
    train(**vars(p.parse_args()))
