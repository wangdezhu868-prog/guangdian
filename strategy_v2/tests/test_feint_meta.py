"""Synthetic payoff tests, independent of simulation or GPU availability."""
import json

import pytest
import torch

from strategy_v2.feint_meta import solve


def test_nontransitive_response_sequence():
    p = torch.tensor([[.5, 0., 1.], [1., .5, 0.], [0., 1., .5]], requires_grad=True)
    result = solve(p)
    json.dumps(result, allow_nan=False)
    assert result["iterations"] == 3
    assert [step["pool"] for step in result["history"]] == [[0], [0, 1], [0, 1, 2]]
    assert [step["exploitability"] for step in result["history"]] == pytest.approx([.5, .5, 0.])
    assert result["mixture"] == pytest.approx([1 / 3] * 3)
    assert result["scores_against_mixture"] == pytest.approx([.5] * 3)
    assert result["exploitability"] < 1e-8


def test_average_both_seats_and_discard_diagonal_bias():
    p = torch.tensor([[.2, .625], [.75, 1.]], dtype=torch.float64)
    result = solve(p)
    assert result["history"][0]["exploitability"] == pytest.approx(.0625)
    assert result["mixture"] == [0., 1.]
    assert result["best_response"] == 1
    assert result["scores_against_mixture"] == pytest.approx([.4375, .5])
    assert solve(p, seed_index=1)["iterations"] == 1
    assert solve(torch.zeros((1, 1)))["mixture"] == [1.]


def test_mixture_is_minimax_in_full_empirical_pool():
    generator = torch.Generator().manual_seed(71)
    for k in (5, 8, 16):
        p = torch.rand(k, k, generator=generator, dtype=torch.float64)
        result = solve(p, seed_index=k - 1)
        x = torch.tensor(result["mixture"], dtype=torch.float64)
        assert x.min() >= 0 and x.sum().item() == pytest.approx(1.)
        assert ((p - p.T) @ x).max() <= 2e-8
        assert result["iterations"] <= k


@pytest.mark.parametrize("p", [
    torch.zeros(0, 0), torch.ones(2, 1), torch.zeros(2), torch.tensor([[float("nan")]]),
    torch.tensor([[-1.]]), torch.tensor([[1.5]]),
])
def test_invalid_matrix_cannot_enter_league(p):
    with pytest.raises(ValueError):
        solve(p)


def test_invalid_index_or_type():
    with pytest.raises(TypeError):
        solve(torch.tensor([[1]]))
    for seed in (-1, 1, 0.2, True):
        with pytest.raises(ValueError):
            solve(torch.ones(1, 1), seed)
