"""Regression checks for training masks, checkpoint selection and PSRO pairs."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from strategy_v2 import ppo_hrl
from strategy_v2.policy_net import load_checkpoint
from strategy_v2.psro_league import build_bpr_bundle, evaluate_pair_matrix_gpu


def test_terminal_credit_excludes_invalid_worlds_and_keeps_tail():
    device = "cuda:0"
    rewards = torch.ones(5, 3, device=device)
    active = torch.ones_like(rewards)
    active[2:, 1] = 0
    rewards[:, 2] = torch.nan
    valid, wins, losses = ppo_hrl._terminal_rewards(
        rewards, active, torch.tensor([1, 1, 0], device=device),
        torch.tensor([0, 0, 1], device=device), torch.zeros(3, 2, device=device),
        torch.tensor([0, 1, 1], device=device), golden=True,
    )
    assert valid.tolist() == [True, True, False]
    assert wins.tolist() == [True, False, False]
    assert losses.tolist() == [False, True, False]
    assert active[:, 2].sum() == 0
    assert rewards[:, 2].sum() == 0
    assert rewards[:, 1].tolist() == [1, -11, 0, 0, 0]
    chunks = ppo_hrl._time_chunks(rewards, 3)
    assert chunks[:, 3].tolist() == [1, 13, 0]


def test_psro_only_uses_complete_color_pairs_across_batches():
    # First layout has only a valid red win. Second layout is two losses.
    batches = iter([
        {"final_valid": np.array([1, 0, 1]), "final_winner": [0, 0, 1]},
        {"final_valid": np.ones(3), "final_winner": [0, 0, 0]},
    ])
    runner = SimpleNamespace(n=3, play_matches=lambda *args, **kwargs: next(batches))
    matrix, _ = evaluate_pair_matrix_gpu(runner, ["red", "white"], {}, layouts=2)
    assert matrix[0, 1] == 0 and matrix[1, 0] == 1
    runner.play_matches = lambda *args, **kwargs: {
        "final_valid": np.array([1, 0, 1]), "final_winner": [0, 1, 1],
    }
    with pytest.raises(RuntimeError, match="No complete valid"):
        evaluate_pair_matrix_gpu(runner, ["red", "white"], {}, layouts=1)


def test_new_bundle_paths_and_fallback_evidence(tmp_path):
    generalist = tmp_path / "generalist" / "policy_best.pt"
    generalist.parent.mkdir()
    generalist.touch()
    generalist.with_suffix(".onnx").touch()
    bundle = build_bpr_bundle(
        tmp_path / "league", ["test"], [f"nn:{generalist}"],
        np.array([[0.5]]), np.array([1.0]),
    )
    spec = json.loads(bundle.read_text(encoding="utf8"))
    model = spec["portfolio_entries"][0]
    for key in ("path", "onnx_path"):
        assert not Path(model[key]).is_absolute()
        assert (bundle.parent / model[key]).is_file()
    assert spec["archetype_counter_detail"]["guard_camper"]["expected_rate"] is None


def test_training_snapshot_and_interruption_resume(tmp_path, monkeypatch):
    # Inject deterministic scores and a one-parameter CUDA update. This checks
    # the trainer's real checkpoint logic without launching a league.
    runner = object.__new__(ppo_hrl.PPORunner)
    runner.n = 2
    runner.device = "cuda:0"
    runner.lr = 0.001
    runner.lidar_opponent = True
    monkeypatch.setattr(ppo_hrl, "export_onnx", lambda *args: None)
    observed = []
    stop = False

    def collect(policy, seeds, opponent_mixture, *, rng, **kwargs):
        update = (seeds[0] - 5100000) // 1000
        if stop and update == 5:
            raise InterruptedError
        draw = torch.rand((), device=runner.device) + float(rng.random())
        observed.append((update, policy.term_head.bias.item(), draw.item()))
        metrics = dict(wins=1, losses=1, ties=0, points_rate=1.0 if update == 3 else 0.0,
                       mean_return=0.0, switches_per_game=0, foul_events=0)
        return draw, metrics

    def update(policy, optimizer, draw):
        optimizer.zero_grad()
        (policy.term_head.bias * draw).sum().backward()
        optimizer.step()
        return {"ent": 0.0}

    runner._collect_episode_batch = collect
    runner._ppo_update = update
    options = dict(updates=6, seed_base=5100000, save_every=2, bc_batches=0)
    best, expected_history = runner.train(tmp_path / "clean", **options)
    expert, info = load_checkpoint(best, device=runner.device)
    assert info["evaluation_batch"] == 3 and info["update"] == 2
    assert expert.term_head.bias.item() == observed[2][1]
    expected = observed.copy()
    observed.clear()
    stop = True
    interrupted = tmp_path / "interrupted"
    with pytest.raises(InterruptedError):
        runner.train(interrupted, **options)
    (interrupted / "train_log.json").write_text("{", encoding="utf8")
    stop = False
    recovered_best, history = runner.train(interrupted, **options)
    assert expected == observed
    assert [r["ema_points_rate"] for r in history] == [r["ema_points_rate"] for r in expected_history]
    recovered, metadata = load_checkpoint(recovered_best, device=runner.device)
    assert metadata == info
    assert recovered.term_head.bias.item() == expert.term_head.bias.item()
