"""ONNX inference for the two local-history estimators. No real actuator commands."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from strategy_v2.gain_live import GainLivePolicy
from strategy_v2.adapt_plan import PLANS,LABELS,LOG,decide
from strategy_v2.adapt_joint import view
from strategy_v2.mind_features import ACTIONS,DIRECTIONS


class AdaptivePolicy(GainLivePolicy):
    """Caller supplies rectified cameras and fresh tracks via SensorLoop."""
    def __init__(self,team,*,profile="read",adapt_model="models/adapt.onnx",**kwargs):
        if profile not in PLANS:raise ValueError(profile)
        super().__init__(team,profile="read",**kwargs)
        self.profile=profile
        self.plan_id=np.array([PLANS.index(profile)],np.int32)
        folder=Path(adapt_model).parent
        config=json.loads((folder/"route.json").read_text("utf8"))
        if (tuple(config["roles"])!=LABELS or
            sha256(Path(adapt_model).read_bytes()).hexdigest()!=config["onnx"]):
            raise ValueError("wrong inference model for routing table")
        self.payoff=np.array(config["payoff"],np.float32)
        self.floor=np.array(config["floor"],np.float32)
        if (self.payoff.shape!=(8,) or self.floor.shape!=(2,) or
            not (np.abs(self.payoff)<=1).all() or not ((self.floor>=0)&(self.floor<=1)).all()):
            raise ValueError("invalid routing calibration")
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.adapt=ort.InferenceSession(str(adapt_model),sess_options=opt,providers=["CPUExecutionProvider"])
        self._clear_opponent()

    def _clear_opponent(self):
        super()._clear_opponent()
        self.hx=np.zeros((2,1,64),np.float32)
        self.cx=np.zeros_like(self.hx)
        self.style=self.reply=None
        self.gate=np.zeros((1,LOG),np.float32)

    def _forecast(self,car,summary,post,kin,t):
        if not super()._forecast(car,summary,post,kin,t):return False
        self.style,self.reply,self.hx,self.cx=self.adapt.run(None,dict(
            frame=self.hist[:,-1],h=self.hx,c=self.cx,prior=self.pred))
        return (self.style.shape==(1,8) and self.reply.shape==(1,6,3,12) and
                self.hx.shape==self.cx.shape==(2,1,64) and
                all(np.isfinite(v).all() for v in (self.style,self.reply,self.hx,self.cx)))

    def _choose(self,t,car,kin,summary):
        return decide(np,self.plan_id,t,self.context,self.now,self.future,car[None],kin[None],summary[None],
                      self.side,self.state,self.gain,self.unc,self.memory,self.style,self.reply,
                      self.payoff,self.floor,self.gate)

    def _filter_action(self,*args,**kwargs):
        result=super()._filter_action(*args,**kwargs)
        if self._reason is None:
            q=self.reply[0]
            # The previous forecaster still feeds the original gain network.
            # Retain its fields intact for debugging and downstream compatibility.
            self._info.update(
                reference_behavior=dict(zip(LABELS,self.style[0].tolist())),
                forecast_direction=[DIRECTIONS[i] for i in q[0,:,:5].argmax(-1)],
                forecast_3s={a:dict(zip(DIRECTIONS,q[i,1,:5].tolist())) for i,a in enumerate(ACTIONS)},
                change_vs_base_3s={a:float(q[i,1,5]) for i,a in enumerate(ACTIONS) if i},
                response_table_3s=view(q),
                draw_3s=dict(base=float(q[0,1,6]),action=float(q[2,1,6])),
                recall_3s=dict(base=float(q[0,1,7]),action=float(q[3,1,7])),
                raw_react_advantage=dict(draw=float(q[2,1,8]-q[2,1,10]),recall=float(q[3,1,9]-q[3,1,11])),
                last_expert=("gain" if self.gate[0,4] else "read") if self.gate[0,0]+self.gate[0,8] else None,
                expert_changes=int(self.gate[0,3]),expected_gain=float(self.gate[0,11]))
        return result
