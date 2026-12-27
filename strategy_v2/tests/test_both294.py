"""Frozen model inference and causal checks on historical worlds only."""
import json

import numpy as np
import pytest

from strategy_v2.both294 import OUT, HEADS, MODES, decide, design, utility, Both
from strategy_v2.both294_data import inputs
from strategy_v2.both294_eval import choices, READ, late_inputs, models, seal, SEAL
from strategy_v2.both294_guard import fallback
from strategy_v2.both294_live import local_action
from strategy_v2.reserve_backward import restore


@pytest.fixture(scope="module")
def past():
    folder = OUT.parent/"reply294"/"fixed"
    rows = np.arange(0, 2304, 19)
    with np.load(folder/"data.npz") as d:
        local = {k: d[k][rows] for k in READ}
    with np.load(folder/"choices.npz") as z:
        refs = {k: z[k][rows] for k in ("whole", "reply")}
    return local, refs


def test_replay_frozen_controls_and_causal_parents(past):
    assert seal() == json.loads(SEAL.read_text("utf8"))
    d, refs = past
    paths = choices(d)
    for k in refs:
        np.testing.assert_array_equal(paths[k], refs[k])
    # Right subtree observations cannot alter the parent at 105.
    changed = dict(d, x=d["x"][::-1].copy(), tracks=d["tracks"][::-1].copy())
    for k, other in choices(changed).items():
        np.testing.assert_array_equal(other//3, paths[k]//3)
    # Fill every unreachable branch with NaNs to detect accidental reads.
    allowed = np.zeros_like(d["ready"])
    for ids in paths.values():
        allowed[np.arange(len(ids)), 3*(ids//3)] = True
    x = d["x"].copy()
    x[~allowed] = np.nan
    for k, other in choices(dict(d, x=x)).items():
        np.testing.assert_array_equal(other, paths[k])


def test_single_parent_online_matches_tree(past):
    d, _ = past
    model, _ = models()
    weights = [restore(s) for s in ("greedy", "late")]
    arg, ok = inputs(d)
    paths = choices(d)
    for mode in MODES+("both_guard",):
        a, pending, _ = local_action(model, arg, ok, False, mode, weights)
        child, fresh = late_inputs(d, 3*np.arange(len(a))+a)
        b, _, pred = local_action(model, child, fresh, True, mode, weights, pending)
        np.testing.assert_array_equal(3*a+b, paths[mode])
        np.testing.assert_allclose(pred["paired_gain"], pred["win"]-pred["win"][:, :1]+
                                   .5*(pred["draw"]-pred["draw"][:, :1]), atol=1e-12)


def test_stale_invalid_and_unknown_stage(past):
    arg, ok = inputs(past[0])
    heads, q = Both().run(arg, False)
    assert set(heads) == set(HEADS)
    for values in q.values():
        a, b = decide(values, np.zeros_like(ok), False)
        assert not a.any() and not b.any()
    with pytest.raises(ValueError):
        design(arg, True)
    with pytest.raises(ValueError):
        design(dict(arg, past=arg["past"][:, 1:]), False)


def test_adverse_response_penalized_and_guarded():
    h = {key: np.zeros((2, 3)) for key in HEADS}
    h["rival_in"][:, 1] = 6
    h["turn"][:, 2] = .75
    h["adverse_turn"][:, 2] = .2
    q = utility(h)
    assert (q["both"][:, 1] < q["both_no_score"][:, 1]).all()
    assert (q["both"][:, 2] < q["both_no_turn"][:, 2]).all()
    h["paired_gain"][:, 1] = .1
    h["alert"][0, 1] = .1
    a = fallback(h, np.ones(2, int), np.zeros(2, int), True)
    np.testing.assert_array_equal(a, [0, 1])


def test_unpacked_replay_uses_numpy_only():
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile
    import subprocess
    import sys
    from strategy_v2.both294 import digest
    from strategy_v2.both294_pack import BLOCKED
    meta = json.loads((OUT/"package.json").read_text("utf8"))
    path = OUT/"both294_numpy.zip"
    assert meta["sha256"] == digest(path)
    with np.load(OUT/"one_car.npz", allow_pickle=False) as z:
        assert set(z) == {"side", "first", "prior"} | {
            stage + key for stage in ("mid_", "late_") for key in ("x", "stage", "tracks", "ready")
        }
        assert z["mid_x"].shape == z["late_x"].shape == (1, 11, 58)
    with TemporaryDirectory(dir=OUT) as dest:
        with ZipFile(path) as z:
            z.extractall(dest)
        run = subprocess.run([sys.executable, "-I", "-B", "-c", BLOCKED], cwd=dest,
                             text=True, capture_output=True, check=True)
    assert "PASS: both and both_guard" in run.stdout
