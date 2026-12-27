"""CUDA recurrent PPO, on-policy mirror plus archived policies. Both use on-board camera."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import warp as wp

from strategy_v2.paired_review import ROOT, RESULTS, MODELS, save
from strategy_v2.ppo_hrl import PPORunner
from strategy_v2.policy_net import export_onnx, load_checkpoint, save_checkpoint

OUT=RESULTS/"g3"
PRIOR=RESULTS/"strategy_next"/"gold_train"/"policy_final.pt"
MIX=[("self_play",.50),("nn:"+str(MODELS["ppo"]),.25),("nn:"+str(MODELS["br3"]),.125),("v2_stage_buzzer",.125)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BothCameras:
    def __init__(self,arena):
        self.base=arena

    def __getattr__(self,name):
        return getattr(self.base,name)

    def reset(self,seeds,**kw):
        if not kw["golden"] or kw["lidar_opponent"]:
            raise ValueError("Camera gold only")
        self.base.reset(seeds,shared_localization=True,**kw)
        if wp.to_torch(self.base._lidar_mask).any().item():
            raise RuntimeError("Unexpected tracker")
        return self


class MirrorRunner(PPORunner):
    def _collect_episode_batch(self,policy,seeds,opponent_mixture,**kw):
        # PPO changes parameters only after all trajectories have been collected.
        # Reproduce only the sampled ids for logging, never consume RNG state.
        from copy import deepcopy
        rng=deepcopy(kw["rng"])
        names,probs=zip(*opponent_mixture)
        sampled=rng.choice(names,size=self.n,p=probs)
        batch,stats=super()._collect_episode_batch(policy,seeds,opponent_mixture,
                                                   self_play_policy=policy,**kw)
        stats["mirror_requested"]=int((sampled=="self_play").sum())
        return batch,stats


def train(out=OUT/"train",updates=8,nworld=160,seed=15300000):
    if not torch.cuda.is_available() or nworld<2 or nworld%2 or nworld>1000 or updates<1:
        raise ValueError("CUDA, positive updates and even 2..1000 world count required")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    setup=dict(seed=seed,nworld=nworld,updates=updates,sensors="both camera",shared_localization=True,
               phase="gold",opponents=MIX,learning_rate=1e-4,dr_start_frac=.5,
               seed_ranges=[[seed+u*1000,seed+u*1000+nworld-1] for u in range(1,updates+1)],
               selection="fixed last update",device=torch.cuda.get_device_name(),
               sha256={p.relative_to(ROOT.parent).as_posix():digest(p) for p in
                   [Path(__file__),ROOT/"ppo_hrl.py",ROOT/"arena_v2.py",ROOT/"policy_net.py",
                    ROOT/"skills.py",ROOT/"belief.py",MODELS["ppo"],MODELS["br3"]]})
    dest=out/"manifest.json"
    if dest.exists():
        if json.loads(dest.read_text("utf8"))!=json.loads(json.dumps(setup)):
            raise ValueError("Protocol differs")
    elif any(out.iterdir()):
        raise FileExistsError(out)
    else:
        save(dest,setup)
    runner=MirrorRunner(nworld=nworld,lidar_opponent=False,lr=setup["learning_rate"])
    runner.arena=BothCameras(runner.arena)
    _,hist=runner.train(out,updates=updates,opponent_mixture=MIX,init_checkpoint=MODELS["ppo"],
                        golden_every=1,bc_batches=0,seed_base=seed,save_every=1,
                        dr_start_frac=setup["dr_start_frac"],resume=True)
    model,meta=load_checkpoint(out/"policy_last.pt",device=runner.device)
    if meta["update"]!=updates or not all(v["golden"] for v in hist):
        raise RuntimeError("Not a gold checkpoint")
    if not torch.stack([torch.isfinite(v).all() for v in model.parameters()]).all().item():
        raise ValueError("Nonfinite weights")
    dst=out/"candidate.pt"
    save_checkpoint(dst,model,dict(update=updates,golden=True,lidar_opponent=False,opponent_lidar=False,
                                  manifest=digest(dest),shared_localization=True))
    onnx=export_onnx(model,dst.with_suffix(".onnx"))
    save(out/"summary.json",dict(valid=sum(v["valid"] for v in hist),
         mirror_requested=sum(v["mirror_requested"] for v in hist),
         hashes={p.name:digest(p) for p in (dst,onnx)}))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=OUT/"train")
    ap.add_argument("--updates",type=int,default=8)
    ap.add_argument("--nworld",type=int,default=160)
    ap.add_argument("--seed",type=int,default=15300000)
    train(**vars(ap.parse_args()))
