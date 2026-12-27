"""Offline one-car check. The only external runtime dependency is NumPy."""
import json
import time

import numpy as np

from strategy_v2.both294 import Both, OUT, ROOT, decide, digest
from strategy_v2.both294_guard import fallback
from strategy_v2.reserve_backward import restore, infer, design, select
from strategy_v2.reserve_inputs import features


class Replay:
    def __init__(self):
        self.policy = Both()
        self.incumbent = [restore(k) for k in ("greedy", "late")]

    def step(self, history, tracks, side, stage, first, previous, past, ready, late):
        """A single local prefix only. The caller supplies the actual prior action."""
        x, p, h = features(history, tracks, side, stage, first, previous, late)
        arg = dict(x=x, p=p, h=h, past=past)
        z, q = self.policy.run(arg, late)
        move, plan = decide(q["both"], ready, late)
        old = select(infer(design(arg), self.incumbent[int(late)]), ready)
        guard = fallback(z, move, old, late)
        return dict(both=int(move[0]), both_guard=int(guard[0]), whole=int(old[0]),
                    tentative=None if late else int(plan[0])), z


def replay():
    checks = ROOT.parent/"SHA256SUMS.json"
    if checks.is_file():
        for name, sha in json.loads(checks.read_text("utf8")).items():
            if digest(ROOT.parent/name) != sha:
                raise ValueError(f"file checksum mismatch: {name}")
    car = Replay()
    with np.load(OUT/"one_car.npz", allow_pickle=False) as obs:
        previous = np.zeros(1, int)
        path = []
        for i, prefix in enumerate(("mid_", "late_")):
            # The 111 s window is loaded only after deciding at 105 s.
            t = time.perf_counter()
            actions, heads = car.step(obs[prefix+"x"], obs[prefix+"tracks"],
                                      obs["side"], obs[prefix+"stage"], obs["first"],
                                      previous, obs["prior"] if not i else obs["mid_x"],
                                      obs[prefix+"ready"], bool(i))
            if not all(np.isfinite(v).all() for v in heads.values()):
                raise ValueError("invalid forecast")
            if not i:
                if actions["both"] != actions["both_guard"]:
                    raise ValueError("the two selectors did not reach a common parent")
                previous[0] = actions["both"]
            path.append(actions)
            print(105+6*i, "s", actions, "elapsed ms", round((time.perf_counter()-t)*1000., 3))
    expected = json.loads((OUT/"one_car_expected.json").read_text("utf8"))
    if path != expected:
        raise ValueError("action parity failure")
    print("PASS: both and both_guard matched the frozen reference")
    return path


if __name__ == "__main__":
    replay()
