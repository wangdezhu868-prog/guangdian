"""ONNX endgame experiment. Shadow by default. No driver writes."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import onnxruntime as ort
from strategy_v2.adapt_live import AdaptivePolicy
from strategy_v2.end_actions import vector,intervene,OPTIONS,TIMES
from strategy_v2.mind_features import DIRECTIONS

class Endpoint:
    def __init__(self,folder):
        folder=Path(folder)
        fit=json.loads((folder/"fit.json").read_text("utf8"))
        if fit["smoke"] or fit["protocol"]["decisions"]!=list(TIMES):
            raise ValueError("require complete training and compatible times")
        self.cut=float(fit["protocol"]["cut"])
        if self.cut!=.015:raise ValueError("different policy threshold")
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.models=[]
        for name in ("first","second"):
            p=folder/(name+".onnx")
            if sha256(p.read_bytes()).hexdigest()!=fit["files"][name]["sha"]:
                raise ValueError("unmatched endgame model")
            self.models.append(ort.InferenceSession(str(p),sess_options=opt,providers=["CPUExecutionProvider"]))
    def infer(self,j,x,prior):
        x=np.ascontiguousarray(x,dtype=np.float32)
        prior=np.ascontiguousarray(prior,dtype=np.float32)
        if j not in (0,1) or x.shape!=(1,429) or prior.shape!=(1,6,3,13):raise ValueError("input shape")
        if not (np.isfinite(x).all() and np.isfinite(prior).all()):raise ValueError("nonfinite input")
        out=self.models[j].run(None,dict(x=x,prior=prior))
        if len(out)!=5 or any(y.shape!=s or not np.isfinite(y).all()
               for y,s in zip(out,[(1,3),(1,3),(1,3,5),(1,3),(1,3)])):
            raise ValueError("invalid endgame model prediction")
        win,adv,cmd,change,sd=[v[0] for v in out]
        a=int(adv.argmax()) if float(adv.max())>self.cut else 0
        report=dict(window_s=TIMES[j]*.15,recommend=OPTIONS[j][a],choices=list(OPTIONS[j]),
           p_win=win.tolist(),adjusted_difference=adv.tolist(),spread=sd.tolist(),
           expected_direction=[DIRECTIONS[i] for i in cmd.argmax(1)],
           direction_probability=cmd.tolist(),change_vs_continue=[0.,*change[1:].tolist()])
        return a,report

class EndLivePolicy(AdaptivePolicy):
    """Use in a SensorLoop. Only first=102s, second=111s are candidates.
    Missing a window never causes an unscheduled catch-up act.
    """
    def __init__(self,team,*,enable_endgame=False,end_models="models/endplan",**kwargs):
        if type(enable_endgame) is not bool:raise ValueError("explicit bool")
        self.enabled=enable_endgame
        self.tree=Endpoint(end_models)
        super().__init__(team,profile="read",**kwargs)
    def reset(self,*,golden=False):
        super().reset(golden=golden)
        self.done=set()
        self.end_history=[]
        self.earlier=0
        self.complete_frames=0
        self.pending=None
    def _clear_opponent(self):
        super()._clear_opponent()
        self.complete_frames=0
        self.pending=None
        self.earlier=0
    def _forecast(self,*args):
        if not super()._forecast(*args):return False
        self.complete_frames+=1
        return True
    def _choose(self,t,car,kin,summary):
        j=next((i for i,k in enumerate(TIMES) if k*.15-1e-7<=t<k*.15+.15-1e-7),None)
        self.pending=None
        if (j is None or j in self.done or self.complete_frames<8 or self._forecast_at is None
            or abs(t-self._forecast_at)>1.e-6 or not (0<=kin[4]<np.float32(.45) and kin[0]>=0)):
            return super()._choose(t,car,kin,summary)
        self.done.add(j)
        x=vector(np,self.hist,self.context,self.state,np.array([self.earlier if j else -1]))
        try:
            a,report=self.tree.infer(j,x,self.pred)
        except (ValueError,RuntimeError,ort.capi.onnxruntime_pybind11_state.Fail,ort.capi.onnxruntime_pybind11_state.InvalidArgument):
            self.pending=dict(window_s=TIMES[j]*.15,executed=OPTIONS[j][0],error="unavailable")
            self.end_history.append(self.pending)
            return super()._choose(t,car,kin,summary)
        effective=a if self.enabled else 0
        if not j:self.earlier=effective
        self.pending=dict(**report,t=float(t),enabled=self.enabled,executed=OPTIONS[j][effective])
        self.end_history.append(self.pending)
        if not effective:return super()._choose(t,car,kin,summary)
        mode,wing,choice=intervene(np,j,np.array([effective]),self.code,t,self.context,self.now,self.future,
             car[None],kin[None],summary[None],self.side,self.state)
        # Existing six-action short-horizon values are not equivalent to the 3 terminal values.
        return mode,wing,np.full((1,6),-1000.,np.float32),choice
    def _filter_action(self,*args,**kwargs):
        result=super()._filter_action(*args,**kwargs)
        if self._reason is None:
            self._info.update(end_window=self.pending,end_enabled=self.enabled)
        return result
