"""Portable G14 contract and timing tests. No match, real network or CUDA needed."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

import strategy_v2.g14_portable as live
from strategy_v2.g10_inputs import DIRECTION, encode
from strategy_v2.g8_inputs import vision


def bundle(root, blob=b"fixture"):
    (root / "risk.onnx").write_bytes(blob)
    (root / "train.json").write_text(json.dumps({"onnx": hashlib.sha256(blob).hexdigest()}), "utf8")


class Fake:
    """Record actual windows and issue three valid categorical distributions."""
    def __init__(self, blob):
        assert blob == b"fixture"
        self.calls = []

    def get_inputs(self):
        return [SimpleNamespace(name="x", type="tensor(float)", shape=["n", 8, 53])]

    def get_outputs(self):
        return [SimpleNamespace(name="forecast", type="tensor(float)", shape=["n", 15])]

    def run(self, names, feeds):
        assert names == ["forecast"] and list(feeds) == ["x"]
        self.calls.append(feeds["x"].copy())
        y = np.zeros((len(feeds["x"]), 15), np.float32)
        y[:, (1, 3, 14)] = 1.
        return [y]


@pytest.fixture
def model(tmp_path, monkeypatch):
    bundle(tmp_path)
    monkeypatch.setattr(live, "_cpu_session", Fake)
    return live.Forecast(tmp_path)


def test_dynamic_and_names(model):
    for n in (1, 3, 17):
        x = np.zeros((n, 8, 106), np.float32)[:, :, ::2]
        y = model.raw(x)
        assert y.shape == (n, 15) and y.dtype == np.float32
        d = live.decode(y[-1])
        assert list(d["outcome"]) == ["our_win", "opponent_win", "unresolved"]
        assert tuple(d["direction_600ms"]) == tuple(d["direction_1200ms"]) == DIRECTION
        assert d["outcome"]["opponent_win"] == d["direction_600ms"]["stop"] == d["direction_1200ms"]["ended"] == 1.


def test_digest_checked_before_session(tmp_path, monkeypatch):
    bundle(tmp_path)
    monkeypatch.setattr(live, "_cpu_session", lambda b: pytest.fail("unverified network was loaded"))
    (tmp_path / "risk.onnx").write_bytes(b"new")
    with pytest.raises(ValueError, match="SHA-256"):
        live.Forecast(tmp_path)
    (tmp_path / "train.json").write_text("{}", "utf8")
    with pytest.raises(ValueError, match="SHA-256"):
        live.Forecast(tmp_path)


def test_reject_malformed(model):
    for x in (np.empty((0, 8, 53), np.float32), np.zeros((8, 53), np.float32),
              np.ones((1, 8, 53), np.float64), np.full((2, 8, 53), np.nan, np.float32)):
        with pytest.raises(ValueError):
            model.raw(x)
    assert not model.session.calls
    model.session.run = lambda names, xs: [np.zeros((1, 15), np.float32)]
    with pytest.raises(ValueError, match="sum"):
        model.raw(np.zeros((1, 8, 53), np.float32))


def frame(t, side=0):
    x = np.zeros(28, np.float32)
    x[0] = 1700. - 7. * t
    x[20] = 2.5 * t
    tr = np.zeros((32, 9), np.float32)
    tr[:, 4] = -1.
    tr[0, :6] = (1540 + t, 1040, side, 4, .15, .9)
    tr[1, :6] = (1100, 910 + t, 1 - side, 2, 0., .7)
    previous = np.array([t - 1, 1 - t], np.float32) / 100.
    return x, tr, previous


def step(model, t, side=0):
    x, tr, cmd = frame(t, side)
    return model.step(t, x, tr, side, None if t == 12 else cmd)


@pytest.mark.parametrize("side", [0, 1])
def test_history_matches_offline_and_shift(model, side):
    encoded = []
    s = np.array([side])
    for t in range(12, 29):
        x, tr, prev = frame(t, side)
        state = vision(x[None], tr[None], s)
        if t > 12:
            encoded.append(encode(t, last, state, tr[None, :, :6], s, prev[None])[0])
        last = state
        y = model.step(t, x, tr, side, None if t == 12 else prev)
        x.fill(0.)
        tr.fill(0.)
        prev.fill(0.)
        if t < 20:
            assert y is None
        else:
            assert y.shape == (15,)
            q = model.session.calls[-1][0]
            np.testing.assert_array_equal(q, np.stack(encoded[-8:]))
            np.testing.assert_array_equal(q[:, 44], np.arange(t - 7, t + 1))
            np.testing.assert_allclose(q[:, 42], (2 * side - 1) * np.arange(t - 8, t) / 100.)
    assert step(model, 29, side) is None
    assert len(model.session.calls) == 9


@pytest.mark.parametrize("cause", ["skip", "repeat", "side", "missing", "inactive", "bad", "reset"])
def test_history_reset(model, cause):
    for t in range(12, 20):
        assert step(model, t) is None
    x, tr, cmd = frame(20)
    if cause == "skip":
        assert step(model, 21) is None
    elif cause == "repeat":
        assert step(model, 19) is None
    elif cause == "side":
        assert step(model, 20, 1) is None
    elif cause == "missing":
        assert model.step(20, x, tr, 0, None) is None
    elif cause == "inactive":
        assert model.step(20, None, None, None, active=False) is None
    elif cause == "bad":
        with pytest.raises(ValueError):
            model.step(20, x, tr, 0, np.vstack([cmd, cmd]))
    else:
        model.reset()
    assert not model.session.calls
    # The repeated tick becomes the first fresh observation at 19, all others restart at 20.
    first = 27 if cause == "repeat" else 28
    for t in range(20, first):
        assert step(model, t) is None
    assert step(model, first).shape == (15,)
    assert len(model.session.calls) == 1


def test_real_cpu_runtime_toy_network(tmp_path):
    """Build a tiny dynamic-batch ONNX graph if the optional exporter is installed."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h, typ = onnx.helper, onnx.TensorProto
    x = h.make_tensor_value_info("x", typ.FLOAT, ["batch", 8, 53])
    y = h.make_tensor_value_info("forecast", typ.FLOAT, ["batch", 15])
    weights = [h.make_tensor("last", typ.INT64, [], [7])]
    nodes = [h.make_node("Gather", ["x", "last"], ["z"], axis=1)]
    names = []
    for a, b in ((0, 3), (3, 9), (9, 15)):
        idx, raw, prob = "i" + str(a), "r" + str(a), "p" + str(a)
        weights.append(h.make_tensor(idx, typ.INT64, [b-a], list(range(a, b))))
        nodes.append(h.make_node("Gather", ["z", idx], [raw], axis=1))
        nodes.append(h.make_node("Softmax", [raw], [prob], axis=1))
        names.append(prob)
    nodes.append(h.make_node("Concat", names, ["forecast"], axis=1))
    graph = h.make_graph(nodes, "test_g14", [x], [y], weights)
    toy = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(toy)
    bundle(tmp_path, toy.SerializeToString())
    model = live.Forecast(tmp_path)
    assert model.session.get_providers() == ["CPUExecutionProvider"]
    for n in (1, 4):
        x = np.random.default_rng(31).normal(size=(n, 8, 53)).astype(np.float32)
        z = np.exp(x[:, -1, :15])
        expected = np.column_stack([q / q.sum(1, keepdims=True) for q in np.split(z, (3, 9), axis=1)])
        np.testing.assert_allclose(model.raw(x), expected, atol=1.e-6, rtol=0.)
