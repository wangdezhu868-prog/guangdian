"""Host replay adapter. Keeps the original 102 s admission check and motion."""
from pathlib import Path

import numpy as np

from strategy_v2.both294 import Both, HEADS, MODES, OUT, decide
from strategy_v2.both294_guard import fallback
from strategy_v2.reserve_backward import design, infer, restore, select
from strategy_v2.reserve_inputs import features
from strategy_v2.reserve_live import ReservePolicy


def local_action(policy, arg, fresh, late, mode, whole, pending=None):
    """Run exactly one decision per batch element. No access to sibling states."""
    z, q = policy.run(arg, late)
    move, plan = decide(q["both" if mode == "both_guard" else mode], fresh, late)
    if mode == "both_guard":
        incumbent = select(infer(design(arg), whole[int(late)]), fresh)
        move = fallback(z, move, incumbent, late)
        if not late:
            plan = None
    if mode == "both_commit" and late:
        if pending is None:
            raise ValueError("missing 105 s plan")
        move = np.where(fresh, pending, 0)
    return move, plan, z


class BothPolicy(ReservePolicy):
    """Read-only bridge to a verified Mini294 sensor stream."""
    def __init__(self, team, *, models_root="models", both_dir=OUT, strategy="both"):
        if team not in ("red", "white") or strategy not in MODES + ("both_guard",):
            raise ValueError("invalid team or strategy")
        d = Path(models_root)
        super().__init__(team, mode="observe", regular_model=d/"psro_br_2.onnx",
                         golden_model=d/"ppo_generalist.onnx", models=d/"watch", end_models=d/"endplan",
                         opponent_model=d/"opponent.onnx", adapt_model=d/"adapt.onnx", flow_model=d/"flow.onnx",
                         gain_model=d/"gain.onnx", pulse=d/"pulse", reserve=d/"reserve")
        self.tactic = strategy
        self.both = Both(both_dir)
        self.whole = ([restore(k, d/"reserve") for k in ("greedy", "late")]
                      if strategy == "both_guard" else None)

    def _reset_watch(self):
        super()._reset_watch()
        self.both_before = None
        self.both_pending = None

    def _point(self, i, ready):
        if i == 0:
            self.both_before = None
            self.both_pending = None
            return super()._point(i, ready)
        late = i == 2
        offset = 20 if late else 0
        if [j for j, v in self.slots] != list(range(offset, offset+11)):
            raise ValueError("missing observations")
        history = np.stack([v for j, v in self.slots], 1)
        if not late:
            self.both_before = history.copy()
        prior = self.both_before if late else self.tape[:, -11:]
        if prior is None:
            raise ValueError("missing 105 s history")
        x, p, h = features(history, self.regular.belief.tracks[None], self.side, self.state[:, 0],
                           np.asarray(self.path[:1]), np.asarray(self.path[1:2]), late)
        move, plan, z = local_action(self.both, dict(x=x, p=p, h=h, past=prior), ready,
                                     late, self.tactic, self.whole, self.both_pending)
        if not late:
            self.both_pending = plan
        return int(move[0]), dict(recommended=int(move[0]), method=self.tactic,
                                  tentative=None if plan is None else int(plan[0]),
                                  forecast={k: z[k][0].tolist() for k in HEADS})
