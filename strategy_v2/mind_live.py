"""Portable opponent modelling, with the same feedback plan selector as CUDA."""
import json
from hashlib import sha256
import numpy as np
import onnxruntime as ort
from pathlib import Path

from strategy_v2.feint_live import FeintLivePolicy,_FLOW_MODE
from strategy_v2.feint_plan import STAGES,NAMES
from strategy_v2.feint_motion_cpu import steer
from strategy_v2.mind_features import features,HISTORY,WIDTH,ACTIONS,DIRECTIONS
from strategy_v2.mind_plan import decide,MEMORY,PROFILES
from strategy_v2.mind_camera import MultiBelief


class MindLivePolicy(FeintLivePolicy):
    def __init__(self,team,*,profile="read",opponent_model="models/opponent.onnx",goal_model=None,**kwargs):
        if profile not in PROFILES:
            raise ValueError(profile)
        self.plan_id=np.array([PROFILES.index(profile)],np.int32)
        super().__init__(team,profile="read",**kwargs)
        for bot in (self.regular,self.sprint):
            bot.belief=MultiBelief(bot.side)
        self.profile=profile
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.observer=ort.InferenceSession(str(opponent_model),sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.goal_names=("hold_home","recover_home","pressure_our_goal","open_play")
        path=goal_model or Path(opponent_model).with_name("goal.onnx")
        self.goals=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
        alert=json.loads(Path(path).with_name("balance.json").read_text(encoding="utf8"))
        for key,source in (("opponent.onnx",opponent_model),("goal.onnx",path)):
            if sha256(Path(source).read_bytes()).hexdigest()!=alert["hashes"][key]:
                raise ValueError("alert calibration and model differ")
        self.alert_weights=np.asarray(alert["weights"],dtype=np.float64)
        if (tuple(alert["classes"])!=self.goal_names or self.alert_weights.shape!=(3,4)
                or not np.isfinite(self.alert_weights).all() or not (self.alert_weights>0).all()):
            raise ValueError("invalid alert calibration")

    def _clear_opponent(self):
        self.memory=np.zeros((1,MEMORY),np.float32)
        self.hist=np.zeros((1,HISTORY,WIDTH),np.float32)
        self.pred=self.spread=None
        self.zone=None

    def _choose(self,t,car,kin,summary):
        return decide(np,self.plan_id,t,self.context,self.now,self.future,
                      car[None],kin[None],summary[None],self.side,self.state,self.pred,self.spread,self.memory)

    def command(self,observation,**kwargs):
        bot=self.sprint if self.golden else self.regular
        bot.belief.regions=observation.get("visible_regions_mm")
        return super().command(observation,**kwargs)

    def reset(self,*,golden=False):
        super().reset(golden=golden)
        self._clear_opponent()

    def _forecast(self,car,summary,post,kin,t):
        if not super()._forecast(car,summary,post,kin,t):
            return False
        x=features(np,t,self.context,self.now,car[None],kin[None],summary[None],
                   self.side,self.prev,self.cmd)
        self.hist=np.roll(self.hist,-1,axis=1)
        self.hist[:,-1]=x
        self.pred,self.spread=self.observer.run(["pred","spread"],{"history":self.hist})
        if not all(v.shape==(1,6,3,13) and np.isfinite(v).all() for v in (self.pred,self.spread)):
            return False
        # Diagnostic only. Frozen control comparisons use the reaction
        # forecast, not the separate target-zone classifier.
        self.zone=self.goals.run(["zone"],{"history":self.hist,"forecast":self.pred})[0]
        return self.zone.shape==(1,6,3,4) and np.isfinite(self.zone).all()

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
            intent,lane,utility,revised=self._choose(t,car,kin,summary)
            if (intent[0] not in range(len(_FLOW_MODE)) or lane[0] not in (-1, 0, 1)
                    or not np.isfinite(self.state).all() or self.state[0, 0] not in range(len(STAGES))):
                reason = "invalid_plan"

        self._reason = reason
        if reason is not None:
            # Cancel a pending feint on signal loss. The parent forces zero
            # velocity after skill execution, even if the fallback would move.
            mode, flank = 1, 0
            self.state.fill(0.)
            self._clear_opponent()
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

            forecast=self.pred[0]
            self._info.update(
                natural_direction=[DIRECTIONS[i] for i in forecast[0,:,:5].argmax(1)],
                natural_zone=[self.goal_names[i] for i in self.zone[0,0].argmax(1)],
                zone_alert=[self.goal_names[i] for i in (self.zone[0,0]*self.alert_weights).argmax(1)],
                pressure_probs=self.zone[0,0,:,2].tolist(),
                zone_probs_4_8s={a:dict(zip(self.goal_names,self.zone[0,i,2].tolist()))
                                  for i,a in enumerate(ACTIONS)},
                natural_probs=forecast[0,:,:5].tolist(),
                change_3s={a:float(forecast[i,1,7]) for i,a in enumerate(ACTIONS) if i},
                leave_4_8s=forecast[:,2,12].tolist(),return_4_8s=forecast[:,2,11].tolist(),
                plan_values={a:float(u) if u>-999. else None for a,u in zip(ACTIONS,utility[0])},
                revise_to=ACTIONS[int(revised[0])] if revised[0]>=0 else None,
                revisions=int(self.memory[0,1]+self.memory[0,3]),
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
