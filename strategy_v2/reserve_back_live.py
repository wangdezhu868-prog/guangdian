"""Optional tree-only tactical choices, alongside neural forecasts. No actuation."""
from pathlib import Path
import numpy as np
from strategy_v2.reserve_backward import restore,infer,select,design
from strategy_v2.reserve_live import ReservePolicy
from strategy_v2.reserve_inputs import features
class BackwardPolicy(ReservePolicy):
    def __init__(self,team,*,method="exact",record_only=True,reserve="models/reserve",**kwargs):
        if method not in ("exact","max","greedy","only111"):raise ValueError("unknown planner")
        root=Path(reserve)
        self.method=method
        self.forest=[None if method=="only111" else restore(method,root),restore("late",root)]
        super().__init__(team,mode="observe" if record_only else "reserve",reserve=root,**kwargs)
    def _point(self,i,ready):
        # Same sensors, initial release, observation validity checks and stop handling.
        a,item=super()._point(i,ready)
        if i==0:return a,dict(**item,method=self.method)
        x=np.stack([p for _,p in self.slots],1)
        rows,tracks,context=features(x,self.regular.belief.tracks[None],self.side,self.state[:,0],
                np.array(self.path[:1]),np.array(self.path[1:2]),i==2)
        v=design(dict(x=rows,p=tracks,h=context))
        f=self.forest[i-1]
        q=infer(v,f) if f is not None else np.zeros((1,3))
        chosen=int(select(q,ready)[0])
        if not np.isfinite(q).all():raise ValueError("invalid forecast")
        self.pending=0
        for key in ("planned","tentative"):
            if key in item:item["neural_"+key]=item.pop(key)
        item["neural_recommendation"]=item["recommended"]
        item.update(method=self.method,advantage=q[0].tolist(),recommended=chosen)
        return chosen,item
