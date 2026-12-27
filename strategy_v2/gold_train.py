"""Short CUDA-only gold fine-tune of the archived PPO generalist.

The fixed final update is the candidate. Training EMA and sampled opponents
are training diagnostics only. Evaluate separately on disjoint layouts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import warp as wp

from strategy_v2.paired_review import MODELS, ROOT, RESULTS, save
from strategy_v2.policy_net import export_onnx, load_checkpoint, save_checkpoint
from strategy_v2.ppo_hrl import PPORunner


DEFAULT_OUT = RESULTS / "strategy_next" / "gold_train"
BR1 = RESULTS / "psro_league" / "br_round_1" / "policy_best.pt"
SEED = 9050000
MIXTURE = [("v2_stage_buzzer", .50), ("nn:" + str(BR1), .25), ("nn:" + str(MODELS["br2"]), .25)]


@wp.kernel(enable_backward=False)
def _set_tracker(learner: wp.array(dtype=int), mask: wp.array2d(dtype=int)):
    w = wp.tid()
    side = learner[w]
    mask[w, side] = 0
    mask[w, 1 - side] = 1


class GoldArena:
    """Reuse the trainer's per-batch shuffled colors before the first observation."""
    def __init__(self, arena, learner):
        self.base = arena
        self.learner = learner

    def __getattr__(self, name):
        return getattr(self.base, name)

    def reset(self, seeds, **kwargs):
        if not kwargs["golden"] or kwargs["lidar_opponent"]:
            raise ValueError("Only camera-side gold training is supported")
        self.base.reset(seeds, shared_localization=True, **kwargs)
        # _collect_episode_batch assigns _learn_side_wp just before reset,
        # on this same CUDA stream. Navigation consumes the mask in observe().
        wp.launch(_set_tracker, self.base.n, [self.learner, self.base._lidar_mask],
                  device=self.base.dev)
        return self


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(out=DEFAULT_OUT, updates=4, nworld=48, seed=SEED):
    if not torch.cuda.is_available():
        raise RuntimeError("Gold training requires CUDA")
    if updates < 1 or nworld < 2 or nworld > 1000 or nworld % 2:
        raise ValueError("Use positive updates with an even world count from 2 to 1000")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    sources = [ROOT / f"{name}.py" for name in (
        "gold_train", "ppo_hrl", "policy_net", "arena_v2", "skills", "belief",
        "opponent_model", "obs_builder", "hysteresis_switcher", "legacy_adapter",
    )]
    sources += [ROOT.parent / "win_lab" / name for name in ("device_arena.py", "warp_match.py")]
    sources += [MODELS["ppo"], BR1, MODELS["br2"]]
    setup = dict(
        phase="gold_only", source="ppo_generalist", device=torch.cuda.get_device_name(),
        learner_lidar=False, opponent_lidar=True, shared_localization=True,
        updates=updates, nworld=nworld, seed_base=seed, learning_rate=1e-4, dr_start_frac=.75,
        opponent_mixture=dict(MIXTURE), selection="fixed_final_update",
        train_seeds=[[seed + i*1000, seed + i*1000 + nworld - 1] for i in range(1, updates+1)],
        sha256={p.relative_to(ROOT.parent).as_posix(): digest(p) for p in sources},
    )
    if manifest.exists():
        if json.loads(manifest.read_text("utf8")) != setup:
            raise ValueError("Protocol or weights changed. Choose a fresh --out directory.")
    elif any(out.iterdir()):
        raise ValueError("Unidentified files in output directory. Choose a fresh --out.")
    else:
        save(manifest, setup)

    runner = PPORunner(nworld=nworld, lidar_opponent=False, lr=setup["learning_rate"])
    runner.arena = GoldArena(runner.arena, runner._learn_side_wp)
    _, history = runner.train(
        out, updates=updates, opponent_mixture=MIXTURE, init_checkpoint=MODELS["ppo"],
        golden_every=1, bc_batches=0, seed_base=seed, save_every=1,
        dr_start_frac=setup["dr_start_frac"], resume=True,
    )
    policy, metadata = load_checkpoint(out / "policy_last.pt", device=runner.device)
    if metadata["update"] != updates or len(history) != updates or not all(row["golden"] for row in history):
        raise RuntimeError("Unexpected training horizon or non-gold rollout")
    if not torch.stack([torch.isfinite(p).all() for p in policy.parameters()]).all().item():
        raise FloatingPointError("Refusing to publish nonfinite weights")
    final = out / "policy_final.pt"
    save_checkpoint(final, policy, dict(update=updates, selection="fixed_final_update",
                    golden=True, lidar_opponent=False, opponent_lidar=True,
                    shared_localization=True, manifest_sha256=digest(manifest)))
    onnx = export_onnx(policy, final.with_suffix(".onnx"))
    save(out / "training_summary.json", dict(
        train_valid=sum(row["valid"] for row in history),
        updates=updates, holdout_evaluated=False, candidate=final.name,
        sha256={p.name: digest(p) for p in (final, onnx)},
    ))
    print("Candidate for disjoint holdout:", final, flush=True)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--nworld", type=int, default=48)
    parser.add_argument("--seed", type=int, default=SEED)
    train(**vars(parser.parse_args()))
