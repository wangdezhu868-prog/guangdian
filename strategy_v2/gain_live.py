"""Portable extension. No simulator or GPU required for inference."""
import numpy as np
import onnxruntime as ort
from strategy_v2.mind_live import MindLivePolicy
from strategy_v2.gain_plan import NAMES,decide
from strategy_v2.mind_features import ACTIONS


class GainLivePolicy(MindLivePolicy):
    def __init__(self,team,*,profile="read",gain_model="models/gain.onnx",**kwargs):
        if profile not in NAMES[:-1]:
            raise ValueError(profile)
        super().__init__(team,profile="read",**kwargs)
        self.plan_id=np.array([NAMES.index(profile)],np.int32)
        self.profile=profile
        cfg=ort.SessionOptions()
        cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
        self.ranker=ort.InferenceSession(str(gain_model),sess_options=cfg,providers=["CPUExecutionProvider"])

    def _clear_opponent(self):
        super()._clear_opponent()
        self.gain=self.unc=None

    def _forecast(self,car,summary,post,kin,t):
        if not super()._forecast(car,summary,post,kin,t):
            return False
        self.gain,self.unc=self.ranker.run(None,{"history":self.hist,"pred":self.pred})
        return all(a.shape==(1,6,3,3) and np.isfinite(a).all() for a in (self.gain,self.unc))

    def _choose(self,t,car,kin,summary):
        return decide(np,self.plan_id,t,self.context,self.now,self.future,
                      car[None],kin[None],summary[None],self.side,self.state,self.gain,self.unc,self.memory)

    def _filter_action(self,*args,**kwargs):
        result=super()._filter_action(*args,**kwargs)
        if self._reason is None:
            p=self.gain[0,:,2,0]
            self._info.update(relative_points_4_8s=dict(zip(ACTIONS,(p-p[0]).tolist())),
                           estimated_spread=dict(zip(ACTIONS,self.unc[0,:,2,0].tolist())),
                           early_start_count=int(self.memory[0,4]),
                           revisions=int(self.memory[0,1]+self.memory[0,3]+self.memory[0,4]))
        return result
