"""Realtime intervention observer and opt-in two-decision policy. No PyTorch/simulator imports."""
from pathlib import Path
import numpy as np
from strategy_v2.pulse_live import PulsePolicy,AdaptivePolicy,fresh,intervene,ERRORS,session,read
from strategy_v2.relay_rules import align,choose,prior,release,LABELS,WIDTH,utility
from strategy_v2.watch_rule import row

class Reaction:
    def __init__(self,path):
        path=Path(path)
        self.net=session(path,"relay.onnx",read(path/"trained.json"),"onnx")
    def infer(self,x):
        if x.dtype!=np.float32 or x.ndim!=3 or not len(x) or x.shape[-1]!=WIDTH+66 or not 1<=x.shape[1]<=11 or not np.isfinite(x).all():
            raise ValueError("bad input")
        y=self.net.run(list(LABELS),{"x":x})
        for j,shape in enumerate(((x.shape[1],25),(3,3,5),(2,3),(2,3,2,4),(2,3,3),(3,),(3,3,3),(3,),(2,))):
            q=y[j]
            if q.shape!=(len(x),*shape) or not np.isfinite(q).all() or q.min()<-1.e-6 or q.max()>1.00001:
                raise ValueError("bad output")
            if j not in (2,5,8) and not np.allclose(q.sum((-1,-2) if j==4 else -1),1.,atol=2.e-5):
                raise ValueError("unnormalized")
        return y
    def update(self,x):
        y=self.infer(x)
        pair=y[0][0,-1].reshape(5,5)
        item=dict(observations=x.shape[1],baseline_direction=pair.sum(1).tolist(),actual_direction=pair.sum(0).tolist(),
             shift_probability=float(1-np.trace(pair)),target_s=105.)
        if x.shape[1]==11:
            main,raw,val=choose(y,np.ones(1,bool))
            item.update(next=int(main[0]),optimistic=int(raw[0]),gain=utility(y)[0].tolist(),adjusted=val[0].tolist(),
                forecasts=y[1][0].tolist(),turn=y[2][0].tolist(),response=y[3][0].tolist(),zone=y[6][0].tolist(),
                alert=y[5][0].tolist(),sd=y[-1][0].tolist())
        return item

class RelayPolicy(PulsePolicy):
    """Read-only observe by default. Enable selective/relay/raw only for replay and tests."""
    def __init__(self,team,*,mode="observe",relay="models/relay",**kwargs):
        if mode not in ("observe","old","selective","relay","raw"):raise ValueError("bad mode")
        self.relay_mode=mode
        self.reaction=Reaction(relay)
        super().__init__(team,strategy="observe",**kwargs)
    def _reset_watch(self):
        super()._reset_watch()
        self.branch=None
        self.taps=[]
        self.updates=[]
        self.failed=False
    def _entry(self):
        y,tree=self.pulse.forecast(self.tape)
        stage=self.state[:,0]
        q=int(release(self.tape,stage,np.ones(1,bool),tree[:,:2])[0])
        old=int(q==1)
        a={"observe":0,"old":old}.get(self.relay_mode,q)
        return a,dict(old=old,suggested=q,gain=tree[0,:2].tolist(),stage=int(stage[0])),prior(y,tree,np.array([a])) if a else None
    def _observe(self,t,car,kin,summary):
        item=None
        if self.golden or self.seen_stamp!=t or self.failed:return 0,0,item
        if 102.-1.e-7<=t<102.15-1.e-7 and 0 not in self.used:
            self.used.add(0)
            if self.filled!=171 or not fresh(kin[None])[0]:
                self.failed=True
                return 0,0,None
            act,item,self.branch=self._entry()
            return 0,act,item
        return 0,0,None
    def _choose(self,t,car,kin,summary):
        self.readings=(car[None,:2].copy(),kin[None,:5].copy())
        self.at=None
        j=act=0
        def base():return AdaptivePolicy._choose(self,t,car,kin,summary)
        if self.golden:return base()
        try:
            j,act,item=self._observe(t,car,kin,summary)
            if (self.branch is not None and self.seen_stamp==t and not self.failed and 1 not in self.used
                    and 102.-1.e-7<=t<105.15-1.e-7):
                clock=102.+.30*len(self.taps)
                if not -1.e-7<=t-clock<.15-1.e-7:
                    self.failed=True
                    return base()
                self.taps.append(row(np,self.hist,self.context).copy())
                frames=np.stack(self.taps,1)
                if not np.array_equal(frames[:,0],self.tape[:,-1]):raise ValueError("misaligned")
                note=self.reaction.update(align(frames,self.branch))
                note.update(t=float(t))
                self.updates.append(note)
                if len(self.taps)==11:
                    self.used.add(1)
                    good=bool(fresh(kin[None])[0])
                    j=1
                    item=dict(proposed=note["next"],raw=note["optimistic"],fresh=good)
                    if good:
                        act={"relay":note["next"],"raw":note["optimistic"]}.get(self.relay_mode,0)
            if item is None:return base()
        except ERRORS:
            self.failed=True
            self.branch=None
            act=0
            item=dict(error="inference_unavailable")
        self.at=dict(**item,t=float(t),mode=self.relay_mode,executed=act,index=j)
        self.reports.append(self.at)
        if not act:return base()
        v,w,opt=intervene(np,j,np.array([act],np.int32),self.code,t,self.context,self.now,self.future,
               car[None],kin[None],summary[None],self.side,self.state)
        if not j:self.executed=act
        self.released=True
        return v,w,np.full((1,6),-1000.,np.float32),opt
