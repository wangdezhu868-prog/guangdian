"""Cross-controller scheduling and paired inference regressions."""
from pathlib import Path

import torch

from strategy_v2.benchmark_v2 import format_difference, layout_bootstrap_diff
from strategy_v2.match_runner import _BPRPortfolioGPU, _merge_decisions
from strategy_v2.obs_builder import OBS_DIM
from strategy_v2.phase_review import join_periods
from strategy_v2.skills import N_SKILLS


def test_mixed_batch_keeps_rule_decisions_on_intermediate_ticks():
    proposals = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cuda")
    requests = torch.ones_like(proposals)
    chosen, switch = torch.empty_like(proposals), torch.empty_like(requests)
    slots = tuple(torch.tensor([[0, 1], [1, 0]], device="cuda").unbind())
    skill = torch.tensor([6, 7], dtype=torch.int32, device="cuda")
    decisions = [(slots, skill, torch.ones_like(skill))]
    _merge_decisions(chosen, switch, proposals, requests, decisions, True)
    assert chosen.tolist() == [[0, 6], [7, 3]]
    assert switch.tolist() == [[1, 1], [1, 1]]
    proposals.add_(1)
    _merge_decisions(chosen, switch, proposals, requests, decisions, False)
    assert chosen.tolist() == [[1, 6], [7, 4]]
    assert switch.tolist() == [[1, 0], [0, 1]]


def test_portfolio_selects_sixth_type_and_honors_its_dwell():
    bundle = Path(__file__).parents[1] / "results" / "psro_league" / "bpr_bundle.json"
    policy = _BPRPortfolioGPU(str(bundle))
    policy.reset(2)
    obs = torch.zeros((2, OBS_DIM), device="cuda")
    mask = torch.ones((2, N_SKILLS), device="cuda")
    commands = torch.zeros(2, dtype=torch.int32, device="cuda")
    post = torch.zeros((2, 6), device="cuda")
    post[:, 5] = 1.0
    alert = torch.tensor([0.2, 0.8], device="cuda")
    policy.act_batch(obs, mask, post, alert, 0., commands, commands)
    assert policy.active_member.tolist() == [2, 3]
    post[:, 5], post[:, 0] = 0., 1.
    policy.act_batch(obs, mask, post, alert, 3.9, commands, commands)
    assert policy.active_member.tolist() == [2, 3]
    policy.act_batch(obs, mask, post, alert, 4.2, commands, commands)
    assert policy.active_member.tolist() == [0, 3]
    assert policy.member_changes.tolist() == [1, 0]
    assert policy.exploit_ticks[:, 5].tolist() == [1, 0]


def test_pairing_rejects_orphan_color_and_uses_layout_clusters():
    a = [[0., float("nan"), 1., 1.], [1., 1., 1., 1.]]
    b = [[1., 0., 0., 0.], [0., 0., 0., 0.]]
    result = layout_bootstrap_diff(a, b)
    assert result["common_games"] == 6 and result["common_layouts"] == 2
    assert result["ci95"] == [100., 100.]
    empty = layout_bootstrap_diff([[1., float("nan")]], [[0., 1.]])
    assert empty["diff_pp"] is None and empty["ci95"] is None
    assert "无共同" in format_difference(empty)


def test_phase_join_never_replaces_decisive_or_invalid_regulation():
    reg = dict(valid=torch.tensor([1, 1, 1, 0, 1, 1], device="cuda"),
               winner=torch.tensor([0, 1, -1, -1, -1, -1], device="cuda"))
    probe = dict(gold_probe_valid=torch.tensor([0, 1, 1, 1, 0, 1], device="cuda"),
                 gold_probe_winner=torch.tensor([-1, 0, 1, 0, -1, -1], device="cuda"))
    result = join_periods(reg, probe)
    assert result["final_valid"].tolist() == [1, 1, 1, 0, 0, 1]
    assert result["did_gold"].tolist() == [0, 0, 1, 0, 1, 1]
    assert result["final_winner"].tolist() == [0, 1, 1, -1, -1, -1]
