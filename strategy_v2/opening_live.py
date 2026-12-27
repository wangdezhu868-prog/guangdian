"""Optional, opt-in replay of a *single* tactical substitution in the opening window."""
import numpy as np
from strategy_v2.adapt_live import AdaptivePolicy
from strategy_v2.feint_plan import step
from strategy_v2.mind_features import prime

def substitute(mode,t,before,after,car,kin,side,ctx,now,future,sums):
    """Override only a fresh read draw in the first 150 ms after 20 seconds."""
    if mode not in ("wait","direct","read"):raise ValueError(mode)
    if (mode=="read" or not 20.<=t<20.15 or after[0,0]!=1 or
        before[0,0] not in (0,8) or before[0,10]!=0 or
        not 0.<=kin[0,4]<np.float32(.45) or kin[0,0]<0.):
        return None
    alt=before.copy()
    pick=np.array([int(mode=="direct")],np.int32)
    prime(np,pick,t,car,kin,side,alt)
    m,f=step(np,np.array([4],np.int32),t,ctx,now,future,car,kin,sums,side,alt)
    after[:]=alt
    return m,f,pick

class OpeningPolicy(AdaptivePolicy):
    def __init__(self,team,*,opening="read",**kwargs):
        if opening not in ("wait","direct","read"):raise ValueError(opening)
        self.opening=opening
        self.replaced=False
        super().__init__(team,profile="read",**kwargs)

    def reset(self,*,golden=False):
        self.replaced=False
        super().reset(golden=golden)

    def _choose(self,t,car,kin,summary):
        before=self.state.copy()
        m,f,scores,chosen=super()._choose(t,car,kin,summary)
        if not self.replaced:
            change=substitute(self.opening,t,before,self.state,car[None],kin[None],self.side,self.context,
                              self.now,self.future,summary[None])
            if change is not None:
                m,f,chosen=change
                self.replaced=True
        return m,f,scores,chosen

    def _filter_action(self,*args,**kwargs):
        result=super()._filter_action(*args,**kwargs)
        if self._reason is None:
            self._info.update(opening_variant=self.opening,replaced_first_draw=self.replaced)
        return result
