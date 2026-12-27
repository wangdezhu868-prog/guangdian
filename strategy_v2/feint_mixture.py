"""Draw one restricted PSRO policy at match start. Portable implementation."""
import json
import math
from pathlib import Path
import random

from strategy_v2.feint_live import FeintLivePolicy, PROFILES
from strategy_v2.portable_runtime import PhaseLivePolicy


def draw_profile(league, seed=None):
    names = league["arms"]
    weights = league["solver"]["mixture"]
    if len(names)!=len(weights) or len(set(names))!=len(names):
        raise ValueError("Invalid PSRO policy list")
    if any(not math.isfinite(w) or w<0 for w in weights) or not math.isclose(sum(weights),1.,abs_tol=1e-7):
        raise ValueError("Expected a probability distribution")
    if any(name not in (*PROFILES,"bank") and w>0 for name,w in zip(names,weights)):
        raise ValueError("A selected policy is missing from the portable package")
    return random.Random(seed).choices(names,weights=weights,k=1)[0]


def new_match(team, *, seed=None, root="."):
    """Instantiate before the start signal. Do not redraw on sensor resets."""
    root = Path(root)
    spec = json.loads((root/"league.json").read_text(encoding="utf8"))
    name = draw_profile(spec, seed)
    args = dict(regular_model=root/"models/psro_br_2.onnx",golden_model=root/"models/ppo_generalist.onnx")
    if name=="bank":
        bot = PhaseLivePolicy(team,bank_threshold=4,bank_after_s=20.,**args)
    else:
        bot = FeintLivePolicy(team,profile=name,flow_model=root/"models/flow.onnx",**args)
    return name,bot
