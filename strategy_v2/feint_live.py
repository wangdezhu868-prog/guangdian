"""Experimental multi-step controller. No simulator, PyTorch or network required."""
import numpy as np

from strategy_v2.feint_motion_cpu import steer
from strategy_v2.feint_plan import NAMES, POLICIES, STAGES, WIDTH, step
from strategy_v2.flow_live import FlowLivePolicy


PROFILES = ("direct", "draw", "recall", "read", "press")
# Flow's trained context only has six intention slots. The actual maneuver
# remains distinct in the state machine, skill executor and telemetry.
_FLOW_MODE = (0, 1, 2, 3, 4, 5, 4, 4, 4, 2)


class FeintLivePolicy(FlowLivePolicy):
    """Use the standard BR2, Flow and golden ONNX files with live local tracks.

    Prefer flow_stream.SensorLoop for timestamp and control gap checks.
    """

    def __init__(self, team, *, profile="read", regular_model="models/psro_br_2.onnx",
                 golden_model="models/ppo_generalist.onnx", flow_model="models/flow.onnx"):
        if profile not in PROFILES:
            raise ValueError(f"Unknown feint profile {profile!r}, choose from {PROFILES}")
        self.code = np.array([POLICIES.index(profile)], np.int32)
        super().__init__(team, regular_model=regular_model, golden_model=golden_model,
                         flow_model=flow_model)
        self.profile = profile

    def reset(self, *, golden=False):
        super().reset(golden=golden)
        self.state = np.zeros((1, WIDTH), np.float32)

    def _forecast(self, car, summary, post, kin, t):
        # The parent uses self.prev only during encode(). Never map the input
        # of steer(), including the first tick after the planner switches.
        old = int(self.prev[0])
        self.prev[0] = _FLOW_MODE[old]
        try:
            return super()._forecast(car, summary, post, kin, t)
        finally:
            self.prev[0] = old

    def _filter_action(self, car, summary, post, kin, t, chosen, do_switch):
        p = self.regular
        if p.new_cam:
            self._last_camera = p._last_frame_time
        old, prior_stage = int(self.prev[0]), int(self.state[0, 0])
        reason = None
        if kin[4] >= np.float32(.45):
            reason = "tracker_timeout"
        elif t - self._last_camera >= .60 - 1.e-8:
            reason = "camera_timeout"
        elif self._last_camera > t + 1.e-8:
            reason = "clock_mismatch"
        elif p.tick_count % 2 == 0:
            if not self._forecast(car, summary, post, kin, t):
                reason = "invalid_forecast"
        elif self._forecast_at is None or t - self._forecast_at >= .30 - 1.e-8:
            reason = "awaiting_forecast"

        if reason is None:
            intent, lane = step(np, self.code, t, self.context, self.now, self.future,
                                car[None], kin[None], summary[None], self.side, self.state)
            if (intent[0] not in range(len(_FLOW_MODE)) or lane[0] not in (-1, 0, 1)
                    or not np.isfinite(self.state).all() or self.state[0, 0] not in range(len(STAGES))):
                reason = "invalid_plan"

        self._reason = reason
        if reason is not None:
            # Cancel a pending feint on signal loss. The parent forces zero
            # velocity after skill execution, even if the fallback would move.
            mode, flank = 1, 0
            self.state.fill(0.)
            self.hidden.fill(0.)
            self._forecast_at = self.context = self.now = self.future = None
            self._info = dict(decision_reason=reason)
        else:
            mode, flank = int(intent[0]), int(lane[0])
            pred = self.now[0]
            rx = float(pred[4]) * 3000.
            ry = 1000. + float(pred[5]) * 1000.
            decision = ("stage_change" if prior_stage != self.state[0, 0]
                        else "intent_change" if mode != old else "continue")
            self._info = dict(
                decision_reason=decision, prediction_time_s=self._forecast_at,
                score_estimate=pred[:2].tolist(), lead_probability=float(pred[2]),
                behind_probability=float(pred[3]), rival_prediction_mm=[3000.-rx if p.side else rx, ry],
            )

        stage = int(self.state[0, 0])
        self._info.update(
            profile=self.profile, stage=STAGES[stage], stage_id=stage,
            previous_stage=STAGES[prior_stage], flank=flank, intent=NAMES[mode],
            intent_id=mode, previous_intent=NAMES[old], intent_changed=mode != old,
        )
        self.age[0] = (self.age[0] if old == mode else 0.) + .15
        self.prev[0] = mode
        return steer(p.skills, car, kin, t, mode, old, flank, chosen, do_switch)
