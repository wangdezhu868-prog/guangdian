"""Tiny paired-outcome tests. These do not run any physics."""
import json

import pytest
import torch

from strategy_v2.exit_fit import _logistic, _tree, fit, predict


def _write(folder, names=None):
    folder.mkdir()
    data = dict(features=names or ["position", "constant"], times=[92., 106.],
                first_seed=150, layouts=16, opponents=["buzzer"], dr=False)
    (folder / "manifest.json").write_text(json.dumps(data))
    # Position has a shift and scale so inference must use raw coefficients.
    signals = [[400. if j % 2 == 0 else 800., 1.] for j in range(32)]
    outcome = dict(features=[signals, signals], eligible=[[1] * 32, [1] * 32],
                   points=[[.5] * 32, [0, 1] * 16, [0, 1] * 16])
    outcome["eligible"][0][0] = 0
    outcome["points"][0][1] = -1  # invalidates both times
    outcome["points"][2][2] = -1
    (folder / "outcomes.json").write_text(json.dumps(outcome))


def test_fit_filters_ineligible_and_invalid_and_preserves_raw_scale(tmp_path):
    _write(tmp_path / "a")
    result = fit([tmp_path / "a"])
    assert result["training"][0]["eligible_valid_by_time"] == [30, 30]
    assert result["improved_rows"] == result["worse_rows"] == 30
    raw = torch.tensor([[400., 1.], [800., 1.]], device="cuda")
    for name in ("logistic", "tree"):
        assert predict(result[name], raw).tolist() == [False, True]
    _write(tmp_path / "b", ["constant", "position"])
    with pytest.raises(ValueError, match="feature order"):
        fit([tmp_path / "a", tmp_path / "b"])


def test_policy_tree_two_level_interaction_and_ties():
    x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], device="cuda").repeat(12, 1)
    delta = torch.tensor([-1., .5, 1., -.5], device="cuda").repeat(12)
    best = _tree(x, delta)
    assert torch.equal(predict(best, x), delta > 0.)
    for gain in (0., -1., 1.):
        model = _tree(x, torch.full_like(delta, gain))
        assert model["exits"] == [int(gain > 0)] * 4


def test_contrast_magnitude_outweighs_simple_majority_and_no_signal_holds():
    x = torch.ones(40, 2, device="cuda")
    # Three half-point setbacks weigh less than two full-point gains.
    delta = torch.tensor([-.5, -.5, -.5, 1., 1.], device="cuda").repeat(8)
    for algorithm in (_logistic, _tree):
        assert predict(algorithm(x, delta), x).all()
        assert not predict(algorithm(x, torch.zeros_like(delta)), x).any()
