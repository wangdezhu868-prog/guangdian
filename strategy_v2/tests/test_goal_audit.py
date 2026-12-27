"""Small CUDA geometry fixtures only. No physics or model inference."""
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from strategy_v2.goal_audit import audit, report, zones


def test_audit_exact_boundaries():
    x = torch.tensor([[.0335, .3665, .2, .2, .2], [2.9665, 2.6335, 2.8, 2.8, 2.8]], device="cuda")
    y = torch.tensor([1., 1., .7335, 1.2665, 1.], device="cuda")
    side = torch.tensor([[0], [1]], device="cuda")
    assert zones(x, y, side).tolist() == [[1, 2, 3, 4, 0], [1, 2, 3, 4, 0]]


def test_capture_restore_on_error():
    base = object()
    runner = SimpleNamespace(arena=base, skills=None)
    with pytest.raises(RuntimeError):
        with audit(runner):
            raise RuntimeError()
    assert runner.arena is base


def test_disjoint_exit_classes_settlement_and_invalid_filter():
    pos = torch.zeros(5, 3, 10, device="cuda")
    pos[:, :, 4] = 1.5
    pos[:, :, 5] = 1.
    pos[:, :, 7] = 1.5
    pos[:, :, 8] = 1.
    pos[:, :, :4] = torch.tensor([.1835, 1., 2.8, .2], device="cuda")
    # Red exits then re-enters. Its final exit onto the wall happens at settlement.
    pos[1:, 0, 4] = torch.tensor([.2, .5, .2, .0335], device="cuda")
    # White loses a disc across the lower edge.
    pos[1:, 1, 7] = 2.8
    pos[2:, 1, 8] = 1.3
    pos[1, 2, 4] = .2
    score = torch.tensor([[[5, 0], [0, 2], [0, 0]], [[0, 0]] * 3,
                          [[5, 0], [0, 0], [0, 0]]], device="cuda")
    tape = SimpleNamespace(pos=pos, dev=wp.get_device("cuda:0"), count=3, max_control_steps=3,
                           actions=torch.zeros(3, 3, 2, dtype=torch.int32, device="cuda"), scores=score)
    result = dict(valid=[1, 1, 0], disc_colors=[[1, 2]] * 3, disc_values=[[5, 2]] * 3,
                  score=[[0, 0]] * 3, health=[0, 0, 16])
    summary, games, events = report(tape, result, [1, 1, 2], [0, 1, 0])
    assert summary["valid"] == summary["zero_after_own_entry"] == 2
    assert summary["lost_discs_in_zero_games"] == 2
    assert summary["zero_last_exit_boundary"]["short_wall_line"] == 1
    assert summary["zero_last_exit_boundary"]["lower_side"] == 1
    assert summary["zero_lost_at_settlement"] == 1
    assert summary["zero_last_exit_proximity"]["own_near"] == 1
    assert len(events) == 6
    assert events[-1]["time_s"] is None and events[-1]["last_exit_of_lost_disc"]
    assert games[2]["settled_score"] is None
    result["score"][0] = [5, 0]
    with pytest.raises(ValueError, match="different score"):
        report(tape, result, [1, 1, 2], [0, 1, 0])
