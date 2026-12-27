"""Host-only historical supervision. Live model inputs stop at the causal prefix."""
import json

import numpy as np

from strategy_v2.both294 import ROOT, design, digest
from strategy_v2.reserve_inputs import features
from strategy_v2.pulse_data import directions


FIT = [("reserve", s) for s in ("fit", "fixed", "noise")]
FIT += [("confirm294", s) for s in ("fixed", "noise")]
FIT += [("whole294", s) for s in ("standard", "random")]
CHECK = [("reply294", s) for s in ("fixed", "noise")]
BASE = ("side", "role", "board", "color", "value")
FIELDS = ("tape", "first_act", "points", "final", "risk", "score", "first_base")
FIELDS += tuple(k+v for k in ("mid_", "") for v in
                ("x", "tracks", "stage", "ready", "act", "position", "info", "cmd"))


def archive(exp, tag):
    if (exp, tag) not in FIT+CHECK:
        raise ValueError("only completed historical archives are allowed")
    root = ROOT / "results" / exp / tag
    m = json.loads((root/"manifest.json").read_text("utf8"))
    for name, sha in m.get("files", {"data.npz": m.get("sha")}).items():
        if digest(root/name) != sha:
            raise ValueError("archive changed")
    if exp == "whole294":
        with np.load(root/"prefix.npz") as z:
            d = {k: z[k] for k in BASE}
            # Use only the original selective 102 s root for each world.
            ix = (z["allocation"] == 0).argmax(0)
        with np.load(root/"pass0.npz") as a, np.load(root/"pass1.npz") as b:
            for k in FIELDS:
                v = a[k]
                v[ix == 1] = b[k][ix == 1]
                d[k] = v
    else:
        with np.load(root/"data.npz") as z:
            d = {k: z[k] for k in BASE+FIELDS}
    n = m["layouts"]
    rows = np.arange(len(d["board"]))
    assert np.array_equal(d["board"], m["seed"]+(rows//2) % n)
    assert np.array_equal(d["side"], rows % 2)
    assert np.array_equal(d["role"], rows // (2*n))
    assert (d["mid_x"] == d["mid_x"][:, :1]).all()
    assert (d["x"][:, :9] == d["x"][:, (np.arange(9)//3)*3]).all()
    assert (d["mid_act"] == np.where(d["mid_ready"], np.arange(3), 0)).all()
    assert (d["act"][:, :9] == np.where(d["ready"][:, :9], np.arange(9)%3, 0)).all()
    return d


def inputs(d, late=False):
    """Return local data only. 111 s rows are in (world, actual parent) order."""
    n = len(d["side"])
    r = np.repeat(np.arange(n), 3) if late else np.arange(n)
    a = np.tile(np.arange(3), n) if late else np.zeros(n, int)
    k = "" if late else "mid_"
    prior = d["mid_x"][r, 0] if late else d["tape"][:, -11:]
    prev = d["mid_act"][r, a] if late else np.zeros(n, int)
    x, p, h = features(d[k+"x"][r, 3*a], d[k+"tracks"][r, 3*a], d["side"][r],
                       d[k+"stage"][r, 3*a], d["first_act"][r], prev, late)
    return dict(x=x, p=p, h=h, past=prior), d[k+"ready"][r, 3*a]


def in_goal(pos, color):
    x, y = pos[..., 0], pos[..., 1]
    return (y > .7335) & (y < 1.2665) & np.where(
        color == 1, (x > .0335) & (x < .3665), (x > 2.6335) & (x < 2.9665))


def targets(d, late):
    # Final poses, official scores, actuations and opponent commands only here.
    n = len(d["side"])
    r = np.repeat(np.arange(n), 3) if late else np.arange(n)
    a = np.tile(np.arange(3), n) if late else np.zeros(n, int)
    k = "" if late else "mid_"
    ix = (r[:, None], 3*a[:, None] + np.arange(3 if late else 9))
    before = d[k+"info"][r, 3*a]
    alarm = (d["risk"][ix] > before[:, None, 4:7]).any(2)
    own = d["color"][r] == (d["side"][r, None]+1)
    now = in_goal(d[k+"position"][r, 3*a], d["color"][r])[:, None]
    end = in_goal(d["final"][ix], d["color"][r, None])
    flow = np.stack([((delta & mask[:, None])*d["value"][r, None]).sum(2)
                     for mask in (own, ~own) for delta in (now & ~end, ~now & end)], -1)
    p = d["points"][ix]
    valid = p >= 0
    diff = flow[:, :, [1, 3]]-flow[:, :, [0, 2]]
    np.testing.assert_array_equal(diff[valid], (d["score"][ix]-before[:, None, 2:4])[valid])
    cmd = d["cmd"][ix] if late else d["mid_cmd"]
    turn = directions(cmd)[:, :, 1]
    turn = turn != turn[:, :1]
    if not late:
        turn = np.repeat(turn, 3, axis=1)
    paired = p-p[:, :1]
    # Explicitly weight paired changes during fitting, so rare alternatives
    # reversing the winner are not swamped by unchanged positions.
    risk = np.maximum(-paired, 0)*turn
    y = np.concatenate((np.stack((p == 1, p == .5), -1), .1*flow,
                        np.stack((alarm, turn, risk, 2*paired), -1)), -1)
    unique = (a == 0) | (d["mid_act"][r, a] > 0)
    return y.astype("f"), valid.all(1) & unique


def collect(d, late):
    arg, fresh = inputs(d, late)
    y, clean = targets(d, late)
    return dict(x=design(arg, late), y=y, keep=clean & fresh, fresh=fresh,
                board=np.repeat(d["board"], 3 if late else 1))
