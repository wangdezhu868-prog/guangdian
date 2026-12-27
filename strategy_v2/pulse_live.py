"""Portable shadow operation and opt-in release trials. No simulator, no actuator writes."""
from pathlib import Path
import numpy as np
from strategy_v2.watch_live import WatchLivePolicy,AdaptivePolicy,ERRORS,intervene
from strategy_v2.lanes_live import session
from strategy_v2.lanes_motion import steer,fresh
from strategy_v2.pulse_data import read,digest
from strategy_v2.pulse_rule import choices,scores,POLICIES
from strategy_v2.pulse_forest import predict
from strategy_v2 import pulse_credit as credit

class Pulse:
    def __init__(self,folder):
        folder=Path(folder)
        self.model=session(folder,"pulse.onnx",read(folder/"main.json"),"onnx")
        path=folder/"extra.npz"
        if read(folder/"trees.json")["weights"]!=digest(path):raise ValueError("forest checksum")
        with np.load(path,allow_pickle=False) as f:self.forest=dict(f)
        self.early=credit.load(folder) if (folder/'credit.json').exists() else None
    def forecast(self,x):
        if (x.ndim!=3 or x.shape[1] not in (131,171) or x.shape[-1]!=58 or not len(x)
            or x.dtype!=np.float32 or not np.isfinite(x).all()):raise ValueError("need a complete local tape")
        y=self.model.run(["state","paired","behavior","shift","route","contact","uncertainty"],{"x":x})
        for j,shape in enumerate(((3,),(2,3,3),(3,3,5),(2,3),(2,3,2,4),(3,),(2,))):
            a=y[j]
            if a.shape!=(len(x),*shape) or not np.isfinite(a).all() or a.min()<0 or a.max()>1.00001:
                raise ValueError("invalid model output")
            if j in (0,1,2,4):
                if not np.allclose(a.sum((-1,-2) if j==1 else -1),1.,atol=2.e-5):raise ValueError("unnormalized")
        tree=predict(x,self.forest) if x.shape[1]==171 else None
        return y,tree
    def decision(self,x,stage,ok):
        if len(x)!=1:raise ValueError("one car")
        y,tree=self.forecast(x)
        picks=choices(x,np.array([stage]),np.array([ok]),y,tree)
        wait,gain=scores(y)
        result=dict(proposals={k:int(v[0]) for k,v in picks.items()},behind_tie_ahead=y[0][0].tolist(),
             wait_value=float(wait[0]),delta_at_102=gain[0].tolist(),spread=y[6][0].tolist())
        if tree is None and self.early is not None:
            v=predict(x,self.early)
            result["early"]=dict(zip(credit.OUTS,v[0].tolist()))
            result["proposals"]["credit"]=int(ok and stage==8 and credit.select(v)[0])
        if tree is not None:
            result["proposals"]["credit"]=result["proposals"]["pulse"]
            result.update(tree_delta=tree[0,:2].tolist(),direction=y[2][0].tolist(),
               shift=y[3][0].tolist(),route=y[4][0].tolist(),alert=y[5][0].tolist())
        return result

class PulsePolicy(WatchLivePolicy):
    def __init__(self,team,*,strategy="observe",pulse="models/pulse",**kwargs):
        if strategy not in (*POLICIES,"observe","credit"):raise ValueError("policy")
        self.strategy=strategy
        self.pulse=Pulse(pulse)
        if strategy=='credit' and self.pulse.early is None:raise ValueError('missing credit model')
        super().__init__(team,mode="observe",**kwargs)
    def _reset_watch(self):
        super()._reset_watch()
        self.released=False
        self.readings=None
    def _choose(self,t,car,kin,summary):
        self.at=None
        self.readings=(car[None,:2].copy(),kin[None,:5].copy())
        step=next((s for s in (78,102) if s-1.e-7<=t<s+.15-1.e-7),None)
        def base():return AdaptivePolicy._choose(self,t,car,kin,summary)
        if (step is None or step in self.used or self.golden or self.seen_stamp!=t
           or self.filled!=(131 if step==78 else 171) or not fresh(kin[None])[0]):
            return base()
        self.used.add(step)
        try:
            item=self.pulse.decision(self.tape[:,:self.filled],self.state[0,0],True)
            actual=item["proposals"].get(self.strategy,0)
        except ERRORS:
            actual=0
            item={"error":"unavailable"}
        self.at=dict(**item,t=float(t),executed=actual,mode=self.strategy,stage=int(self.state[0,0]))
        self.reports.append(self.at)
        if not actual:return base()
        v,w,option=intervene(np,0,np.array([actual]),self.code,t,self.context,self.now,self.future,
                             car[None],kin[None],summary[None],self.side,self.state)
        self.released=True
        self.executed=actual
        return v,w,np.full((1,6),-1000.,np.float32),option
    def command(self,observation,**kwargs):
        self.readings=None
        answer=super().command(observation,**kwargs)
        if (not self.released or self.golden or self.readings is None or self._reason is not None
                or answer["action"] in ("stop","hold_goal")):return answer
        motion,idx=steer(np,*self.readings,self.cmd.copy())
        if idx[0]:
            self.cmd[:]=motion
            answer.update(vx_m_s=float(motion[0,0]),vy_m_s=float(motion[0,1]),pulse_window=int(idx[0]))
        return answer
