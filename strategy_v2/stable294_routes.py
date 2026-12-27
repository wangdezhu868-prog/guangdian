"""Single car, no actuator access. One update per 600 ms local row from watch_rule.row."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from strategy_v2.stable294_routes_data import FOLDER,digest,read
from strategy_v2.lanes_live import session
def bounded(x):
    return np.clip(x,np.array([.147,-.853],np.float32),np.array([2.853,.853],np.float32))
class Routes:
    def __init__(self,folder=FOLDER):
        d=Path(folder);m=read(d/"net.json")
        if digest(d/"centers.npy")!=m["centers"]:raise ValueError("centers")
        self.centers=np.load(d/"centers.npy",allow_pickle=False)
        if self.centers.shape!=(64,3,2) or not np.isfinite(self.centers).all():raise ValueError("centers")
        self.model=session(d,"route.onnx",m,"onnx")
        self.reset()
    def reset(self):
        self.state=np.zeros((1,1,80),"f")
        self.last=None
    def batch(self,x,state=None):
        if x.ndim!=3 or x.shape[-1]!=58 or not min(x.shape) or x.dtype!=np.float32 or not np.isfinite(x).all():
            raise ValueError("invalid local row")
        if state is None:state=np.zeros((1,len(x),80),"f")
        if state.shape!=(1,len(x),80) or not np.isfinite(state).all() or state.dtype!=np.float32:raise ValueError("state")
        p,d,z,h=self.model.run(None,dict(x=x,state=state))
        if not all(np.isfinite(u).all() for u in (p,d,z,h)):raise ValueError("nonfinite")
        if p.min()<0 or not np.allclose(p.sum(-1),1.,atol=.00002) or z.min()<0 or z.max()>1.:raise ValueError("probability")
        return p,d,z,h
    def update(self,index,local):
        """index is the 0.6s sample number, 0 through 160. Caller uses the real preceding local history."""
        if type(index)!=int or not 0<=index<=160:raise ValueError("index 0..160")
        if self.last is not None and index!=self.last+1:raise ValueError("gap or duplicate, reset before a new track")
        if getattr(local,"shape",None)!=(58,):raise ValueError("row")
        p,d,z,h=self.batch(local[None,None],self.state)
        self.last=index;self.state=h
        if local[6]<=.5:return {"fresh":False,"index":index}
        now=local[2:4]*np.array([3.,1.],"f")
        top=np.argsort(-p[0,0])[:3]
        return dict(index=index,fresh=True,t=round(index*.6,2),horizons=[1.2,3.,6.],current_xy_m=now.tolist(),
              expected_xy_m=bounded(now+d[0,0]).tolist(),p_rival_home=z[0,0,:,0].tolist(),
              p_threat_to_us=z[0,0,:,1].tolist(),routes=[
              dict(mode=int(i),mass=float(p[0,0,i]),xy_m=bounded(now+self.centers[i]).tolist()) for i in top])
def check():
    m=read(FOLDER/"net.json")
    path=FOLDER/"sample.npz"
    assert digest(path)==m["sample"]
    driver=Routes()
    with np.load(path) as f:ref=dict(f)
    x=ref["x"]
    out=driver.batch(x)
    err=max(float(abs(v-ref[k]).max()) for k,v in zip(("prob","delta","zone","memory"),out))
    assert err<.0005
    h=None;seq=[]
    for i in range(x.shape[1]):
        p,d,z,h=driver.batch(x[:,i:i+1],h);seq.append((p,d,z))
    step=max(float(abs(np.concatenate([s[i] for s in seq],1)-out[i]).max()) for i in range(3))
    assert step<.00005 and np.allclose(h,out[-1],atol=.00005)
    latency=[]
    for j in range(3):
        driver.reset()
        for i,v in enumerate(x[j]):
            t=perf_counter();log=driver.update(i,v)
            latency.append(1000.*(perf_counter()-t))
            if v[6]>.5:np.testing.assert_allclose(log["p_rival_home"],out[2][j,i,:,0],atol=5.e-5)
    return dict(cuda_vs_onnx=err,online_vs_batch=step,ms=np.percentile(latency,[50,95,99]).tolist(),n=len(latency))
if __name__=="__main__":print(json.dumps(check()))
