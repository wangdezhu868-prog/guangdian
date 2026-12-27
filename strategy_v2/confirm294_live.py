"""Calibration observer. Online inputs only. Never passes a tactical override to the active policy."""
from pathlib import Path
import numpy as np
from strategy_v2.confirm294_cal import CAL,apply,read,digest
from strategy_v2.reserve_inputs import features
from strategy_v2.reserve_back_live import BackwardPolicy
from strategy_v2.reserve_tree import weights,design,predict

class TurningObserver(BackwardPolicy):
    def __init__(self,team,*,reserve="models/reserve",**kwargs):
        root=Path(reserve)
        self.calibration=read(CAL)
        if self.calibration["source"]!=digest(Path(__file__).with_name("confirm294_cal.py")):
            raise ValueError("recheck calibration version")
        self.turn_models={k:weights(k,root) for k in ("mid","late")}
        super().__init__(team,method="greedy",record_only=True,reserve=root,**kwargs)

    def _point(self,i,ready):
        choice,item=super()._point(i,ready)
        if i==0:return choice,item
        if not ready[0]:
            item.update(turn_3s=None)
            return choice,item
        rows=np.stack([x for _,x in self.slots],1)
        x,p,h=features(rows,self.regular.belief.tracks[None],self.side,self.state[:,0],
                np.array(self.path[:1]),np.array(self.path[1:2]),i==2)
        key="late" if i==2 else "mid"
        v=predict(design(dict(x=x,p=p,h=h)),self.turn_models[key])[:,15:17]
        a=np.asarray(item["change"])[None,:,1]
        q=apply(self.calibration["models"][key],a,v)
        item["turn_3s"]={k:dict(gru=float(a[0,j]),tree=float(v[0,j]),calibrated=float(q[0,j])) for j,k in enumerate(("clear","deliver"))}
        return choice,item
