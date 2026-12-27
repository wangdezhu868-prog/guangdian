"""Portable inference/diagnostics for the Mini. Generates software decisions; no connection to motors."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import onnxruntime as ort
from strategy_v2.watch_live import WatchLivePolicy,ERRORS
from strategy_v2.lanes_motion import change_flank,steer,update,pos,fresh

def session(root,file,info,key):
    path=Path(root)/file
    if sha256(path.read_bytes()).hexdigest()!=info[key]:
        raise ValueError("model checksum mismatch")
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    return ort.InferenceSession(str(path),providers=["CPUExecutionProvider"],sess_options=opts)

def to_mm(q,white):
    """[1.2, 3] from the forecast origin; field coordinates, no future observation."""
    q=np.asarray(q,float)
    if q.shape!=(2,2) or not np.isfinite(q).all():raise ValueError("invalid forecast")
    if white:q=np.stack((3.-q[:,0],q[:,1]),axis=1)
    q=q*1000.+np.array([0.,1000.])
    if not ((q>=[0.,0.])&(q<=[3000.,2000.])).all():raise ValueError("out of bounds")
    return {t:tuple(map(float,p)) for t,p in zip((1.2,3.),q)}

class Lanes:
    def __init__(self,root):
        root=Path(root)
        m=json.loads((root/"manifest.json").read_text("utf8"))
        self.model=session(root,"lanes.onnx",m,"onnx")
        self.roles=m["roles"]
        aux=json.loads((root/"style.json").read_text("utf8"))
        if aux["parent"]!=m["onnx"]:raise ValueError("style model mismatch")
        self.short=session(root,"style.onnx",aux,"onnx")
    def profile(self,x):
        if x.ndim!=3 or not 1<=x.shape[1]<=171 or x.shape[-1]!=58 or x.dtype!=np.float32 or not np.isfinite(x).all():
            raise ValueError("invalid history")
        y=self.short.run(["profile"],{"x":x})[0]
        if y.shape!=(len(x),10) or not np.isfinite(y).all() or not np.allclose(y.sum(1),1.,atol=1e-5):raise ValueError()
        return y
    def predict(self,x):
        if x.ndim!=3 or x.shape[1:]!=(171,58) or x.dtype!=np.float32 or not np.isfinite(x).all():
            raise ValueError("need 171 valid samples")
        out=self.model.run(["style","weight","paths","command","change","alert"],{"x":x})
        for j,(z,shape) in enumerate(zip(out,((10,),(3,12),(3,12,2,2),(3,3,5),(2,3),(3,)))):
            if z.shape!=(len(x),*shape) or not np.isfinite(z).all():raise ValueError("invalid output")
            if j!=2 and (z.min()<0 or z.max()>1):raise ValueError("probability out of range")
            if j in (0,1,3) and not np.allclose(z.sum(-1),1.,atol=1e-5):raise ValueError("invalid distribution")
        return out

class Scout:
    def __init__(self,root):
        m=json.loads((Path(root)/"scout.json").read_text("utf8"))
        self.net=session(root,"scout.onnx",m,"onnx")
        self.reset()
    def reset(self):
        self.h=np.zeros((1,1,40),np.float32)
        self.steps=0
    def step(self,x,white):
        if x.dtype!=np.float32 or x.shape!=(1,1,58) or not np.isfinite(x).all():raise ValueError("invalid input row")
        loc,near,h=self.net.run(["xy","near","hidden"],dict(x=x,h=self.h))
        if (loc.shape!=(1,1,3,2) or near.shape!=(1,1) or h.shape!=self.h.shape or
            not np.isfinite(h).all() or not 0.<=near.item()<=1.):raise ValueError("invalid scout output")
        xy=to_mm(loc[0,0,1:],white)
        xy[.6]=to_mm(loc[0,0,:2],white)[1.2]
        self.h=h
        self.steps+=1
        return dict(read_mm=xy,near_probability=float(near.item()),samples=self.steps)

class LanePolicy(WatchLivePolicy):
    """Use SensorLoop. 'observe' is transparent. window/guided are experimental only."""
    def __init__(self,team,*,lane_mode="observe",lanes="models/lanes",**kwargs):
        if lane_mode not in ("observe","replan","window","guided"):raise ValueError("unknown lane mode")
        self.lane_mode=lane_mode
        self.lane_net=Lanes(lanes)
        self.scout=Scout(lanes)
        super().__init__(team,mode=("observe" if lane_mode=="observe" else "replan"),**kwargs)
    def _reset_watch(self):
        super()._reset_watch()
        self.profiles={}
        self.scout.reset()
        self.trace=[]
        self.scout_failed=False
        self.route_log=[]
        self.start_pred=None
        self.last_motion=None
        self.checked=False
        self.readings=None
        self.lane_error=False
    def _forecast(self,car,summary,post,kin,t):
        before=self.filled
        if not super()._forecast(car,summary,post,kin,t):return False
        if self.filled!=before and not self.scout_failed:
            try:self.trace.append(dict(t=float(t),**self.scout.step(self.tape[:,before:before+1],bool(self.side[0]))))
            except ERRORS:self.scout_failed=True
        if self.filled!=before and self.filled in (21,51,101,151):
            try:
                p=self.lane_net.profile(self.tape[:,:self.filled])[0]
                self.profiles[str(round(t,4))]=dict(zip(self.lane_net.roles,p.tolist()))
            except ERRORS:self.lane_error=True
        return True
    def _choose(self,t,car,kin,summary):
        intent,lane,u,opt=super()._choose(t,car,kin,summary)
        self.readings=(car[None,:2].copy(),kin[None,:5].copy())
        first=(self.at is not None and t<103. and "error" not in self.at)
        later=(self.start_pred is not None and 103.2-1.e-7<=t<103.35-1.e-7 and not self.checked)
        if first:
            try:
                s,w,p,c,y,r=self.lane_net.predict(self.tape)
                self.profiles[str(round(t,4))]=dict(zip(self.lane_net.roles,s[0].tolist()))
                self.start_pred=(w[:,self.executed],p[:,self.executed])
                self.at.update(lane_probabilities=w[0].tolist(),lane_centers=p[0].tolist(),
                    expected_mm={name:to_mm((pi*wi[:,None,None]).sum(0),bool(self.side[0]))
                         for name,wi,pi in zip(("read","probe","direct"),w[0],p[0])},
                    requested_directions=c[0].tolist(),changed=y[0].tolist(),contact_probability=r[0].tolist())
            except ERRORS:
                self.lane_error=True
                self.start_pred=None
        if (first or later) and self.start_pred is not None and fresh(self.readings[1])[0]:
            self.checked=later
            w,p=self.start_pred
            new,adv,q=change_flank(np,*self.readings,self.side,self.state[:,2],w,p,later)
            use=(self.executed==1 and self.state[0,0] in (1.,3.) and self.lane_mode=="guided")
            self.route_log.append(dict(time=float(t),active=bool(use),from_sign=float(lane[0]),
                preference=float(adv[0]),new_sign=float(new[0]) if use else float(lane[0]),
                revised_3s_mm=to_mm((p[0]*q[0,:,None,None]).sum(0),bool(self.side[0]))[3.0]))
            if use:
                self.state[0,2]=new[0]
                lane=new
        return intent,lane,u,opt
    def forecast_mm(self):
        # Do not use the 103.2s posterior to label a 102s forecast.
        if not self.reports or "expected_mm" not in self.reports[0]:return None
        return self.reports[0]["expected_mm"][("read","probe","direct")[self.executed]].copy()
    def command(self,observation,**kwargs):
        self.readings=None
        self.last_motion=None
        answer=super().command(observation,**kwargs)
        if self.trace and self.trace[-1]["t"]==kwargs["elapsed_s"]:answer["if_read"]=self.trace[-1]
        if (self.golden or kwargs["elapsed_s"]<102.-1.e-7 or self.readings is None
            or answer["action"] in ("stop","hold_goal") or self._reason is not None):
            return answer
        old=self.cmd.copy()
        motion,idx=steer(np,*self.readings,old)
        enabled=self.lane_mode in ("window","guided")
        self.last_motion=dict(original=old[0].tolist(),candidate=motion[0].tolist(),choice=int(idx[0]),enabled=enabled)
        if enabled and idx[0]:
            self.cmd[:]=motion
            answer.update(vx_m_s=float(motion[0,0]),vy_m_s=float(motion[0,1]),lane_window=self.last_motion)
        return answer
