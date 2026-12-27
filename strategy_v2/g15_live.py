"""Frozen two-stage G15 advice. Only NumPy and current visual/own route history."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

from strategy_v2.g11_policy import Sensors, pick
from strategy_v2.g8_live import predict, read_model
from strategy_v2.g10_inputs import encode, vision

OUT = Path(__file__).resolve().parent / "results" / "g15"
TIMES = (20, 24)
WEIGHTS = ("g10/window_vision.npz","g10/lane.npz","g10/event.npz","g10/window.json",
           "g11/vision_20.npz","g11/vision_24.npz")


def window(t, local, tracks, own_cmd, side):
    """Six pre-command snapshots ending at t and five preceding own commands."""
    x, tr, cmd = (np.asarray(z, np.float32) for z in (local, tracks, own_cmd))
    if t not in TIMES or x.shape != (6,28) or tr.shape != (6,32,6) or cmd.shape != (5,2):
        raise ValueError("Need 6 local and camera frames, 5 own commands at t=20 or 24")
    if side not in (0,1):
        raise ValueError("Unknown side")
    s = np.array([side])
    states = [vision(x[i:i+1], tr[i:i+1], s) for i in range(6)]
    return np.vstack([encode(t-5+i, states[i-1], states[i], tr[i:i+1], s, cmd[i-1:i])
                      for i in range(1,6)])


class Camera(Sensors):
    """Same visual feature builder as G11, without loading unused touch weights."""
    def __init__(self, root):
        self.tables = {name: read_model(root/"g10"/(name+".npz")) for name in ("window_vision","lane","event")}
        self.limits = json.loads((root/"g10/window.json").read_text("utf8"))["limits"]
        self.old = {t: read_model(root/"g11"/f"vision_{t}.npz") for t in TIMES}

    def features(self, t, hist, tracks, state, side, active):
        hist = np.asarray(hist, np.float32)
        if t not in TIMES or hist.ndim != 3 or hist.shape[1:] != (5,53):
            raise ValueError("Wrong G15 stage or history")
        if not (hist[:,:,44] == np.arange(t-4,t+1)).all():
            raise ValueError("Missing or misaligned G10 frames")
        state = np.asarray(state, np.float32)
        if state.shape != (len(hist),6) or not np.isfinite(state).all():
            raise ValueError("Bad planner state")
        if not np.isin(side,[0,1]).all() or np.shape(side)!=(len(hist),) or np.shape(active)!=(len(hist),):
            raise ValueError("Bad side or activity")
        x,legal,held,fast,_ = self.describe(hist, tracks, state, side, None, "vision")
        adv = predict(x,self.old[t])[:,0]
        request = pick(adv,legal,held) & np.asarray(active,bool)
        return np.column_stack((x,adv)).astype(np.float32), request, fast


def actions(early, late, value, cutoff):
    """Only t=20 may be vetoed. A t=24 decision is queried only on a PPO prefix."""
    defer = early & (value <= cutoff)
    cont = np.where(late,3,0)
    return np.where(early,2,cont), np.where(early & ~defer,2,cont)


class Driver:
    """One live controller per car. A response never writes the motor command."""
    def __init__(self, folder=OUT):
        root = Path(folder)
        manifest = json.loads((root/"fit.json").read_text("utf8"))
        hashes = manifest["weights"]
        files = {f:root.parent/f for f in WEIGHTS}
        files["g15/keep.npz"] = root/"keep.npz"
        for k,path in files.items():
            if sha256(path.read_bytes()).hexdigest()!=hashes[k]:
                raise ValueError("Changed weight: "+k)
        self.cam = Camera(root.parent)
        self.model = read_model(files["g15/keep.npz"])
        self.cutoff = float(manifest["selected"]["cutoff"])
        self.reset()

    def reset(self):
        self.stage = 20
        self.side = None

    def advise(self,t,local,tracks,own_cmd,side,state):
        """Call on a live game only; state=ETA[0,2,10], current, proposed, switch."""
        if t != self.stage or self.side not in (None,side):
            raise ValueError("New match, wrong tick, or one intervention already made")
        state = np.asarray(state,np.float32)
        hist = window(t,local,tracks,own_cmd,side)
        x,on,fast = self.cam.features(t,hist[None],np.asarray(tracks,np.float32)[-1:],
                                      state[None],np.array([side]),np.ones(1,bool))
        estimate = float(predict(x,self.model)[0,0]) if t==20 and on[0] else None
        veto = estimate is not None and estimate<=self.cutoff
        take = bool(on[0] and not veto)
        self.stage = 24 if t==20 and not take else None
        self.side = side
        return dict(tick=t,vision=bool(on[0]),estimated_gain=estimate,deferred=veto,
                    skill=int(fast[0]) if take else None,again_at_24=self.stage==24)
