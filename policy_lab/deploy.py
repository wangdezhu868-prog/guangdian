"""Play a trained policy mixture once per regulation round."""
import json
from pathlib import Path

import numpy as np

from policy_lab.controller import Controller, OPENINGS


def new_controller(team, seed=None, model=None):
    path=Path(model) if model else Path(__file__).with_name("results")/"summary.json"
    profile=json.loads(path.read_text(encoding="utf8"))
    if tuple(profile["order"])!=OPENINGS:
        raise ValueError("Opening names do not match this controller")
    p=np.asarray(profile["train_mixture"],dtype=float)
    if p.shape!=(len(OPENINGS),) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1):
        raise ValueError("Invalid opening distribution")
    chosen=str(np.random.default_rng(seed).choice(OPENINGS,p=p/p.sum()))
    return Controller(team,chosen)
