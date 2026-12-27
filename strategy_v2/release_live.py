"""One optional late exit, reusing the same sensor checks as AdaptivePolicy."""
import numpy as np
from strategy_v2.adapt_live import AdaptivePolicy
from strategy_v2.end_actions import TIMES,intervene
from strategy_v2.end_trigger import need_release

class ReleaseLivePolicy(AdaptivePolicy):
    """observe logs the predicate but takes ordinary read actions. No motor writes."""
    def __init__(self,team,*,exit_mode="observe",**kwargs):
        if exit_mode not in ("observe","probe","direct"):raise ValueError(exit_mode)
        self.exit_mode=exit_mode
        super().__init__(team,profile="read",**kwargs)

    def _clear_opponent(self):
        super()._clear_opponent()
        self.warm_frames=0
    def reset(self,*,golden=False):
        super().reset(golden=golden)
        self.checked=False
        self.record=None

    def _forecast(self,*args):
        if not super()._forecast(*args):return False
        self.warm_frames+=1
        return True

    def _choose(self,t,car,kin,summary):
        start=.15*TIMES[0]
        if (self.checked or not start-1.e-7<=t<start+.15-1.e-7
             or self._forecast_at is None or abs(self._forecast_at-t)>1.e-6 or self.warm_frames<8):
            return super()._choose(t,car,kin,summary)
        self.checked=True
        release=bool(need_release(self.state,self.now,kin[None])[0])
        self.record=dict(t=float(t),active=release,profile=self.exit_mode,phase=int(self.state[0,0]),
                         estimated_lead_difference=float(self.now[0,2]-self.now[0,3]),option=-1)
        if not release or self.exit_mode=="observe":return super()._choose(t,car,kin,summary)
        selected=np.array([1 if self.exit_mode=="probe" else 2],np.int32)
        m,f,option=intervene(np,0,selected,self.code,t,self.context,self.now,self.future,
                              car[None],kin[None],summary[None],self.side,self.state)
        self.record["option"]=int(option[0])
        return m,f,np.full((1,6),-1000.,np.float32),option

    def _filter_action(self,*args,**kwargs):
        result=super()._filter_action(*args,**kwargs)
        if self._reason is None:self._info.update(late_exit=self.record)
        return result
