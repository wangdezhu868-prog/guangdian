"""Portable Flow controller. Uses only NumPy and ONNX Runtime on the vehicle."""
import math

import numpy as np
import onnxruntime as ort

from strategy_v2.flow_features import encode
from strategy_v2.flow_motion_cpu import steer
from strategy_v2.flow_plan import NAMES, PROFILES, decide
from strategy_v2.flow_probe import inspection
from strategy_v2.portable.obs_builder import build_obs_cpu
from strategy_v2.portable_runtime import PhaseLivePolicy


class FlowLivePolicy(PhaseLivePolicy):
    """Predict every other control tick, reassess motion every 150 ms.

    Use a common field frame (mm) and the elapsed match clock (seconds).
    The host still needs a motor watchdog if command() itself stops running.
    """

    def __init__(self, team, *, profile="balanced", regular_model="models/psro_br_2.onnx",
                 golden_model="models/ppo_generalist.onnx", flow_model="models/flow.onnx", active_look=False):
        if profile not in PROFILES:
            raise ValueError(f"Unknown Flow profile {profile!r}")
        self.profile = profile
        self.active_look = bool(active_look)
        super().__init__(team, regular_model=regular_model, golden_model=golden_model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(flow_model), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.regular.action_filter = self._filter_action

    def reset(self, *, golden=False):
        super().reset(golden=golden)
        self.regular.new_cam = False
        self.hidden = np.zeros((1, 1, 96), np.float32)
        self.side = np.array([self.regular.side], np.int64)
        self.prev = np.zeros(1, np.int32)
        self.look_used = np.zeros(1, dtype=bool)
        self.age = np.zeros(1, np.float32)
        self.cmd = np.zeros((1, 2), np.float32)
        self.context = self.now = self.future = None
        self._last_camera = -math.inf
        self._forecast_at = None
        self._reason = None
        self._info = {}

    def _forecast(self, car, summary, post, kin, t):
        p = self.regular
        obs, _ = build_obs_cpu(p.side, car, summary, post, kin, p.skills, t, False)
        pieces, ctx = encode(np, p.belief.tracks[None], obs[None],
                             p.skills.best_route.reshape(1, 12, 12), car[None], kin[None],
                             self.side, self.prev, self.age, self.cmd, np.array([p.new_cam]))
        out = self.session.run(["now", "future", "memory"],
                               {"pieces": pieces, "context": ctx, "hidden": self.hidden})
        shapes = ((1, 6), (1, 6, 3, 5), (1, 1, 96))
        if len(out) != 3 or not all(a.shape == s and np.isfinite(a).all()
                                    for a, s in zip(out, shapes)):
            return False
        self.context, self._forecast_at = ctx, t
        self.now, self.future, self.hidden = out
        return True

    def _filter_action(self, car, summary, post, kin, t, chosen, do_switch):
        p = self.regular
        macro = p.tick_count % 2 == 0
        if p.new_cam:
            self._last_camera = t
        old = int(self.prev[0])
        reason = None
        if kin[4] >= np.float32(.45):
            reason = "tracker_timeout"
        elif t - self._last_camera >= .60 - 1.e-8:
            reason = "camera_timeout"
        elif macro:
            if not self._forecast(car, summary, post, kin, t):
                reason = "invalid_forecast"
        elif self._forecast_at is None or t - self._forecast_at >= .30 - 1.e-8:
            reason = "awaiting_forecast"

        if reason is None:
            plan, values = decide(np, self.profile, t, self.context, self.now, self.future,
                                  car[None], kin[None], summary[None], self.prev, self.age, self.side)
            if self.active_look:
                plan, self.look_used, _ = inspection(
                    np, self.look_used, plan, t, self.context, self.now, car[None],
                    kin[None], summary[None], self.prev, self.age, self.side)
            if (not np.isfinite(plan[0]) or not 0 <= plan[0] < len(NAMES)
                    or np.isnan(values).any() or np.isposinf(values).any()):
                reason = "invalid_plan"
        self._reason = reason
        if reason is not None:
            # A lost sensor must neither keep a cached route moving nor expose
            # last tick's forecast as if it described a new situation.
            mode = 1
            self._forecast_at = None
            self._info = {"decision_reason": reason}
            if reason != "awaiting_forecast":
                self.hidden.fill(0.)
        else:
            mode = int(plan[0])
            predicted = self.now[0]
            rx = float(predicted[4]) * 3000.
            ry = 1000. + float(predicted[5]) * 1000.
            if p.side == 1:
                rx = 3000. - rx
            ranking = values[0]
            decision = "same_intent" if mode == old else (
                "highest_utility" if mode == int(np.argmax(ranking)) else "planner_override")
            self._info = dict(
                decision_reason=decision, prediction_time_s=self._forecast_at,
                score_estimate=predicted[:2].tolist(), lead_probability=float(predicted[2]),
                behind_probability=float(predicted[3]), rival_prediction_mm=[rx, ry],
                utilities={name:float(v) if np.isfinite(v) else None for name,v in zip(NAMES,ranking)},
            )
        self._info.update(intent=NAMES[mode], intent_id=mode, previous_intent=NAMES[old],
                          intent_changed=mode != old, active_look_used=bool(self.look_used[0]))
        self.age[0] = (self.age[0] if old == mode else 0.) + .15
        self.prev[0] = mode
        return steer(p.skills, car, kin, t, mode, old, chosen, do_switch)

    def command(self, observation, *, own_xy, elapsed_s, new_cam=True, tracker_opponent_xy=None,
                tracker_opponent_vxy=None, camera_opponent_xy=None):
        result = super().command(
            observation, own_xy=own_xy, elapsed_s=elapsed_s, new_cam=new_cam,
            tracker_opponent_xy=tracker_opponent_xy, tracker_opponent_vxy=tracker_opponent_vxy,
            camera_opponent_xy=camera_opponent_xy)
        if self.golden or result["action"] == "stop":
            self.cmd.fill(0.)
            return result
        if self.prev[0] == 1:
            action = "stop" if self._reason is not None else "hold_goal"
            result.update(action=action, skill=None, vx_m_s=0., vy_m_s=0.)
        self.cmd[0] = result["vx_m_s"], result["vy_m_s"]
        result.update(self._info)
        return result
