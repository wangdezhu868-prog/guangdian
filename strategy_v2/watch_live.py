"""Stand-alone CPU adapter for the Mini observer. No actuator writes."""
from pathlib import Path
from hashlib import sha256
import json
import onnxruntime as ort
import numpy as np
from strategy_v2.end_live import Endpoint
from strategy_v2.end_actions import vector,intervene,OPTIONS
from strategy_v2.end_trigger import need_release
from strategy_v2.watch_rule import row,recommendations
from strategy_v2.adapt_live import AdaptivePolicy

ERRORS=(ValueError,RuntimeError,ort.capi.onnxruntime_pybind11_state.Fail,
        ort.capi.onnxruntime_pybind11_state.InvalidArgument)
class Watch:
    def __init__(self,folder):
        root=Path(folder)
        info=json.loads((root/"fit.json").read_text("utf8"))
        p=root/"gru.onnx"
        if sha256(p.read_bytes()).hexdigest()!=info["gru_export"]["sha"]:
            raise ValueError("Watch weights failed checksum")
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(p),sess_options=opts,providers=["CPUExecutionProvider"])
    def predict(self,rows):
        if rows.ndim!=3 or rows.shape[1:]!=(171,58) or rows.dtype!=np.float32 or not np.isfinite(rows).all():
            raise ValueError("require 171 finite local observations")
        outputs=self.model.run(["status","branch","motion","turn","risk"],{"x":rows})
        for v,shape in zip(outputs,[(3,),(3,3),(3,3,5),(2,3),(3,)]):
            if (v.shape!=(len(rows),*shape) or not np.isfinite(v).all() or v.min()<0 or v.max()>1):
                raise ValueError("invalid probabilities")
        return outputs

class Effect:
    """Optional four-outcome model. Its forecasts never override a decision."""
    def __init__(self,folder):
        p=Path(folder)/"effect.onnx"
        info=json.loads(p.with_name("fit.json").read_text("utf8"))
        if sha256(p.read_bytes()).hexdigest()!=info["onnx"]:
            raise ValueError("effect model failed checksum")
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(p),sess_options=opt,providers=["CPUExecutionProvider"])
    def predict(self,x):
        if x.shape!=(1,171,58) or not np.isfinite(x).all():
            raise ValueError("incomplete history")
        y=self.model.run(["events"],{"x":x})[0][0]
        if y.shape!=(2,3,2,4) or not np.isfinite(y).all() or not np.allclose(y.sum(-1),1.,atol=1e-5):
            raise ValueError("invalid effect output")
        out={}
        for i,arm in enumerate(("probe","direct")):
            tasks=out[arm]={}
            for j,key in enumerate(("retreat","leave")):
                q=y[i,:,j]
                tasks[key]=dict(if_read=(q[:,2]+q[:,3]).tolist(),if_action=(q[:,1]+q[:,3]).tolist(),
                    action_only=q[:,1].tolist(),read_only=q[:,2].tolist(),both=q[:,3].tolist())
        return out

class WatchLivePolicy(AdaptivePolicy):
    def __init__(self,team,*,mode="observe",models="models/watch",end_models="models/endplan",effect=None,**kwargs):
        if mode not in ("observe","probe","veto","swing","replan"):raise ValueError("unknown mode")
        self.watch_mode=mode
        self.watch_net=Watch(models)
        self.effect=Effect(effect) if effect else None
        self.watch_second=Endpoint(end_models) if mode=="replan" else None
        super().__init__(team,profile="read",**kwargs)
        self._reset_watch()
    def _reset_watch(self):
        self.tape=np.zeros((1,171,58),np.float32)
        self.filled=0
        self.used=set()
        self.executed=0
        self.reports=[]
        self.at=None
        self.seen_stamp=None
    def _clear_opponent(self):
        super()._clear_opponent()
        self._reset_watch()
    def _forecast(self,car,summary,post,kin,t):
        if not super()._forecast(car,summary,post,kin,t):return False
        # Control windows are anchored to match time, not packet count.
        j=int((t+1.e-7)/.6)
        if self.filled==j and j<171 and -1e-7<=t-j*.6<.15-1e-7:
            self.tape[:,j]=row(np,self.hist,self.context)
            self.filled+=1
        self.seen_stamp=t
        return True
    def _choose(self,t,car,kin,summary):
        self.at=None
        j=next((n for n,w in enumerate((102.,111.)) if w-1.e-7<=t<w+.15-1.e-7),None)
        base=super()._choose
        if (j is None or j in self.used or self.seen_stamp!=t or self.filled!=171 or
                kin[0]<0 or not 0<=kin[4]<np.float32(.45)):
            return base(t,car,kin,summary)
        if j and not (self.executed and self.watch_mode=="replan"):
            return base(t,car,kin,summary)
        self.used.add(j)
        try:
            if not j:
                p,b,m,y,r=self.watch_net.predict(self.tape)
                flag=need_release(self.state,self.now,kin[None])
                veto,swing=recommendations(np,flag,self.state[:,0],np.ones(1,bool),self.tape,p,b,y,r)
                actual={"observe":0,"probe":int(flag[0]),"veto":int(veto[0]),
                        "swing":int(swing[0]),"replan":int(swing[0])}[self.watch_mode]
                self.executed=actual
                item=dict(eligible=bool(flag[0]),veto=int(veto[0]),swing=int(swing[0]),
                          behind_tie_ahead=p[0].tolist(),regulation=b[0].tolist(),turn=y[0].tolist(),
                          alert=r[0].tolist(),rival_direction=m[0].argmax(-1).tolist(),
                          movement_probabilities=m[0].tolist())
                if self.effect is not None:
                    try:item["effect"]=self.effect.predict(self.tape)
                    except ERRORS:item["effect"]=None
            else:
                x=vector(np,self.hist,self.context,self.state,np.array([self.executed]))
                actual,item=self.watch_second.infer(j,x,self.pred)
        except ERRORS:
            actual=0
            item={"error":"inference_unavailable"}
        self.at=dict(**item,t=float(t),executed=OPTIONS[j][actual],mode=self.watch_mode)
        self.reports.append(self.at)
        if not actual:return base(t,car,kin,summary)
        v,w,option=intervene(np,j,np.array([actual]),self.code,t,self.context,self.now,self.future,
                             car[None],kin[None],summary[None],self.side,self.state)
        return v,w,np.full((1,6),-1000.,np.float32),option
    def _filter_action(self,*args,**kwargs):
        response=super()._filter_action(*args,**kwargs)
        if self._reason is None and self.at is not None:self._info["watch"]=self.at
        return response
