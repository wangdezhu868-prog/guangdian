"""Read-only by default. Reserve decisions are for offline replay only."""
from pathlib import Path
import numpy as np
from strategy_v2.lanes_live import session
from strategy_v2.pulse_data import read
from strategy_v2.pulse_live import PulsePolicy,AdaptivePolicy,intervene,fresh,ERRORS
from strategy_v2.relay_rules import release
from strategy_v2.watch_rule import row
from strategy_v2.reserve_inputs import KEYS,features,decide

class Predictor:
    def __init__(self,root):
        root=Path(root)
        self.net=session(root,"reserve.onnx",read(root/"trained.json"),"onnx")
    def run(self,x,p,h):
        data=dict(x=x,p=p,h=h)
        n=len(x)
        if n<1:raise ValueError("empty")
        for t,shape in zip(data.values(),[(11,66),(32,14),(17,)]):
            if t.shape!=(n,*shape) or t.dtype!=np.float32 or not np.isfinite(t).all():
                raise ValueError("invalid history or track data")
        y=self.net.run(list(KEYS),data)
        for j,(v,shape) in enumerate(zip(y,[(3,3,25),(3,3),(9,5),(9,),(9,4),(9,)])):
            if v.shape!=(n,*shape) or not np.isfinite(v).all() or v.min()<-1.e-6 or (j!=4 and v.max()>1.00001):
                raise ValueError("invalid output")
            if j in (0,2) and not np.allclose(v.sum(-1),1.,atol=2.e-5):raise ValueError("bad probabilities")
        return y

class ReservePolicy(PulsePolicy):
    def __init__(self,team,*,mode="observe",reserve="models/reserve",**kwargs):
        if mode not in ("observe","selective","reserve","commit","clear_only","late","single","plain","raw"):
            raise ValueError("mode")
        self.setting=mode
        self.predictor=Predictor(reserve)
        super().__init__(team,strategy="observe",**kwargs)
    def _reset_watch(self):
        super()._reset_watch()
        self.slots=[]
        self.pending=0
        self.path=[0,0,0]
        self.abort=False
    def _forecast(self,car,summary,post,kin,t):
        if not super()._forecast(car,summary,post,kin,t):return False
        if 102.-1.e-7<=t<111.15-1.e-7:
            j=int((t-102.+1.e-7)/.30)
            if -1.e-7<=t-102.-j*.30<.15-1.e-7:
                if self.slots and self.slots[-1][0]!=j-1:self.slots.clear()
                self.slots.append((j,row(np,self.hist,self.context).copy()))
                self.slots=self.slots[-11:]
        return True
    def _point(self,i,ready):
        if i==0:
            pred,tree=self.pulse.forecast(self.tape)
            best=int(release(self.tape,self.state[:,0],ready,tree[:,:2])[0])
            return best,dict(recommended=best,delta=tree[0,:2].tolist())
        late=i==2
        if [j for j,_ in self.slots]!=list(range(20 if late else 0,31 if late else 11)):
            raise ValueError("missing observations")
        x=np.stack([a for _,a in self.slots],1)
        args=features(x,self.regular.belief.tracks[None],self.side,self.state[:,0],
                        np.array(self.path[0:1]),np.array(self.path[1:2]),late)
        y=self.predictor.run(*args)
        m=self.setting if self.setting not in ("observe","selective") else "reserve"
        best,val=decide(y,ready,late,m)
        a=int(best[0])
        item=dict(recommended=a if late else a//3,adjusted=val[0,:(3 if late else 9)].tolist(),
                  opponent=y[0][0].reshape(3,3,5,5).sum(2).tolist(),change=y[1][0,1:].tolist(),
                  paired=y[0][0,1:].reshape(2,3,5,5).tolist(),score=(10.*y[4][0,:(3 if late else 9)]).tolist())
        if late:
            item["planned"]=self.pending
            if self.setting=="commit":a=self.pending if ready[0] else 0
        else:
            a,b=divmod(a,3)
            item["tentative"]=b
            if self.setting not in ("selective","observe"):self.pending=b
        if self.setting=="selective":a=0
        return a,item

    def _choose(self,t,car,kin,summary):
        self.at=None
        self.readings=(car[None,:2].copy(),kin[None,:5].copy())
        def base():return AdaptivePolicy._choose(self,t,car,kin,summary)
        j=next((i for i,s in enumerate((102.,105.,111.)) if s-1.e-7<=t<s+.15-1.e-7),None)
        if j is None or self.golden or self.abort or self.seen_stamp!=t or j in self.used:return base()
        if len(self.used)!=j or self.filled!=171:
            self.abort=True
            return base()
        self.used.add(j)
        ready=fresh(kin[None])
        try:
            a,item=self._point(j,ready)
        except ERRORS:
            self.abort=True
            a,item=0,dict(error="unavailable")
        if self.setting=="observe" or not ready[0]:a=0
        self.path[j]=a
        self.at=dict(index=j,t=float(t),mode=self.setting,executed=a,ready=bool(ready[0]),**item)
        self.reports.append(self.at)
        if not a:return base()
        v,w,option=intervene(np,int(j>0),np.array([a]),self.code,t,self.context,self.now,self.future,car[None],kin[None],
                           summary[None],self.side,self.state)
        if not j:self.executed=a
        self.released=True
        return v,w,np.full((1,6),-1000.,np.float32),option
