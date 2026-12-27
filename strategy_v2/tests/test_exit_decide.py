import json
from pathlib import Path
import hashlib
import subprocess
import sys
from zipfile import ZipFile

import pytest
import torch

from strategy_v2.exit_gates import trigger, validate, GATES, TIMES, FEATURES
from strategy_v2.exit_decide import decide, choose, _linear
from strategy_v2.exit_audit import lane_free
from strategy_v2.package_portable import build

DATA = Path(__file__).resolve().parents[1] / "results" / "dynamic_guard"


def test_scalar_batched_causal_agreement():
    weights = json.loads((DATA / "weights.json").read_text("utf8"))
    data = json.loads((DATA / "select" / "outcomes.json").read_text("utf8"))
    x = torch.tensor(data["features"], dtype=torch.float64, device="cuda")
    ok = torch.tensor(data["eligible"], dtype=torch.bool, device="cuda")
    result = decide(x, ok, weights)
    for name in GATES:
        for i, row in enumerate(result[name]):
            reference = next((j+1 for j in range(len(TIMES))
                              if data["eligible"][j][i] and trigger(name, data["features"][j][i], weights)), 0)
            assert row == reference
    assert result == json.loads((DATA / "select" / "decisions.json").read_text("utf8"))
    assert not any(any(v) for v in decide(x, ok & False, weights).values())


def test_cancel_when_rival_is_close_or_stationary_in_goal():
    x = [0.] * len(FEATURES)
    assert lane_free(x)
    x[6] = 1.
    assert not lane_free(x)
    x[6], x[7], x[11] = 0., 1., .20
    assert not lane_free(x)
    x[11] = .21
    assert lane_free(x)


def test_validate_rejects_bad_order_and_truncated_gates():
    weights = json.loads((DATA / "weights.json").read_text("utf8"))
    for name in ("tree", "lsm", "logistic"):
        with pytest.raises(ValueError):
            validate(name, None)
        with pytest.raises(ValueError):
            validate(name, dict(weights, features=list(reversed(FEATURES))))
    with pytest.raises(ValueError):
        validate("lsm_safe", dict(weights, lsm=weights["lsm"][:-1]))
    with pytest.raises(ValueError):
        validate("tree", dict(weights, tree=dict(weights["tree"], exits=[1])))


def test_when_no_profitable_model_keep_guard():
    reports = [{"paired_vs_baseline": {k: dict(common_games=2, exits=1, net_points=0.)
                                       for k in GATES[1:]}} for _ in range(2)]
    assert choose(reports)["gate"] == "static"
    reports[0]["paired_vs_baseline"]["tree"]["net_points"] = 1.
    assert choose(reports)["gate"] == "tree"
    reports[1]["paired_vs_baseline"]["tree"]["net_points"] = -.5
    assert choose(reports)["gate"] == "static"
    x = torch.zeros((10, 5), device="cuda", dtype=torch.float64)
    assert _linear(x, x.new_full((10,), -.5)) == {"weights": [0.] * 5, "bias": -.5}


def test_frozen_archive_is_standalone(tmp_path):
    zipfile = build(tmp_path / "check.zip", guard_dir=DATA)
    with ZipFile(zipfile) as archive:
        for line in archive.read("SHA256SUMS").decode().splitlines():
            digest, key = line.split("  ")
            assert hashlib.sha256(archive.read(key)).hexdigest() == digest
        archive.extractall(tmp_path)
    code = """
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
for key in ('torch', 'warp', 'mujoco', 'win_lab', 'cv2'):
    sys.modules[key] = None
exec(Path('README.md').read_text('utf8').split('```python')[1].split('```')[0])
assert cmd["phase"] == "regulation"
car.reset(golden=True)
assert car.command(packet, own_xy=(380., 1000.), elapsed_s=0.)["phase"] == "golden"
"""
    subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, check=True)


def test_second_model_and_pooled_matching():
    from strategy_v2.exit_report import _pooled
    from strategy_v2.exit_trail import samples
    weights = json.loads((DATA / "trail/weights.json").read_text("utf8"))
    validate("logistic_safe", weights)
    for name in ("select", "select_dr"):
        x, y = samples(DATA / name)
        high = trigger("logistic_safe", x.T, weights)
        diagnostics = weights["diagnostics"][name]
        assert int(high.sum()) == diagnostics["high"]
        assert int(y[high].sum()) == diagnostics["high_behind"]
    a = torch.tensor([1., 0., .5, 1., 1., 0., .5, 1.], device="cuda")
    b = torch.tensor([0., 0., .5, float("nan"), 0., 0., .5, 1.], device="cuda")
    out = _pooled([(a, b, 2), (a, b, 2)])
    assert out["n"] == 12 and out["better"] == 4 and out["pp"] == 33.33
