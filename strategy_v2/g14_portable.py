"""CPU-only G14 diagnostics. No policy, simulator, training data or opponent commands."""
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

from strategy_v2.g10_inputs import DIRECTION, WIDTH, encode
from strategy_v2.g8_inputs import vision

HISTORY = 8
START, STOP = 20, 28
OUTCOME = ("our_win", "opponent_win", "unresolved")
GROUPS = (("outcome", OUTCOME), ("direction_600ms", DIRECTION), ("direction_1200ms", DIRECTION))
SIZE = sum(len(keys) for _, keys in GROUPS)


def _probabilities(y, n):
    if not isinstance(y, np.ndarray) or y.shape != (n, SIZE) or y.dtype != np.float32:
        raise ValueError("Expected float32 [N,15] forecast")
    if not np.isfinite(y).all() or (y < 0.).any() or (y > 1.).any():
        raise ValueError("Non-finite or invalid forecast probabilities")
    for head in np.split(y, (3, 9), axis=1):
        if not np.allclose(head.sum(axis=1), 1., atol=1.e-5, rtol=0.):
            raise ValueError("Each of the three forecast heads must sum to one")
    return y


def decode(y):
    """Name the three probability vectors of one [15] result. No threshold or action."""
    y = np.asarray(y, dtype=np.float32)
    _probabilities(y[None], 1)
    return {key: dict(zip(labels, p.tolist()))
            for (key, labels), p in zip(GROUPS, np.split(y, (3, 9)))}


def _cpu_session(blob):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(blob, sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("The G14 observer requires CPUExecutionProvider only")
    return session


def _check_node(nodes, name, dims):
    if len(nodes) != 1 or nodes[0].name != name or nodes[0].type != "tensor(float)":
        raise ValueError("Unexpected ONNX binding for " + name)
    shape = nodes[0].shape
    if not shape or len(shape) != 1 + len(dims) or isinstance(shape[0], int):
        raise ValueError("Expected dynamic batch for " + name)
    if any(isinstance(actual, int) and actual != expected for actual, expected in zip(shape[1:], dims)):
        raise ValueError("Wrong ONNX shape for " + name)


class Forecast:
    """One streaming car per instance. raw() has no effect on the stream."""

    def __init__(self, model_dir):
        path = Path(model_dir)
        spec = json.loads((path / "train.json").read_text(encoding="utf-8"))
        blob = (path / "risk.onnx").read_bytes()
        self.sha256 = hashlib.sha256(blob).hexdigest()
        if not isinstance(spec, dict) or spec.get("onnx") != self.sha256:
            raise ValueError("risk.onnx SHA-256 differs from train.json")
        self.session = _cpu_session(blob)
        _check_node(self.session.get_inputs(), "x", (HISTORY, WIDTH))
        _check_node(self.session.get_outputs(), "forecast", (SIZE,))
        self.reset()

    def raw(self, x):
        """Run [N,8,53] float32 unnormalized G10 windows, return [N,15] probabilities."""
        x = np.asarray(x)
        if x.ndim != 3 or not len(x) or x.shape[1:] != (HISTORY, WIDTH) or x.dtype != np.float32:
            raise ValueError("Expected non-empty float32 [N,8,53] G10 windows")
        if not np.isfinite(x).all():
            raise ValueError("Non-finite G10 windows")
        y, = self.session.run(["forecast"], {"x": np.ascontiguousarray(x)})
        return _probabilities(y, len(x))

    def reset(self):
        """Clear only the live history. Call on a new game or clock reset."""
        self._last = self._side = self._prev = None
        self._frames = deque(maxlen=HISTORY)

    def step(self, t, local, tracks, side, cmd=None, *, active=True):
        """Use a pre-command observation at t and *our* issued command at t-1, in m/s.

        Returns a [15] float32 vector only on a complete live history at ticks 20..28.
        A missed observation or missing prior command restarts warm-up at this frame.
        """
        try:
            return self._step(t, local, tracks, side, cmd, active)
        except Exception:
            self.reset()
            raise

    def _step(self, t, local, tracks, side, cmd, active):
        if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer)) or t < 0:
            raise ValueError("t must be a non-negative integer tick")
        t = int(t)
        if not isinstance(active, (bool, np.bool_)):
            raise ValueError("active must be a boolean")
        if not active or not START - HISTORY <= t <= STOP:
            self.reset()
            return None
        if not isinstance(side, (int, np.integer)) or isinstance(side, (bool, np.bool_)) or side not in (0, 1):
            raise ValueError("side must be red 0 or white 1")
        s = np.array([int(side)])
        x = np.asarray(local, dtype=np.float32)
        tr = np.asarray(tracks, dtype=np.float32)
        if x.shape != (28,) or tr.ndim != 2 or tr.shape[0] != 32 or tr.shape[1] < 6:
            raise ValueError("Expected single-car local[28] and tracks[32,6 or more]")
        tr = tr[None, :, :6]
        now = vision(x[None], tr, s)
        prev_cmd = None if cmd is None else np.asarray(cmd, dtype=np.float32)
        if prev_cmd is not None and (prev_cmd.shape != (2,) or not np.isfinite(prev_cmd).all()):
            raise ValueError("cmd must be the previous own velocity [vx,vy] in m/s")
        if self._last != t - 1 or self._side != side or prev_cmd is None:
            self.reset()
        else:
            self._frames.append(encode(t, self._prev, now, tr, s, prev_cmd[None])[0])
        self._last, self._side, self._prev = t, int(side), now
        if t < START or len(self._frames) != HISTORY:
            return None
        return self.raw(np.stack(self._frames)[None])[0]
