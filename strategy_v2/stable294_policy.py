"""Match-local two-decision planning. Only uses observed history. No torch dependency."""
from pathlib import Path
import numpy as np
from strategy_v2.stable294_data import IN,OUTPUT,MODEL
from strategy_v2.pulse_data import read,digest
from strategy_v2.lanes_live import session
from strategy_v2.reply294_policy import inputs,recommendations,matrix
from strategy_v2.both294 import LIMIT

KINDS=["safe_net","free_net","without_response_cost","old_window","no_revision","no_flow","mean_gate"]
SHAPES=[(5,),(2,),(3,5),(2,3,25),(2,3),(3,3,5),(3,3),(3,3,4),(3,3),(3,3,3)]
def arguments(arg,late):
    v=inputs(arg)
    if (arg["h"][:,-1]!=float(late)).any():raise ValueError("wrong decision time")
    long=arg["long"]
    if long.shape!=(len(v["x"]),35,58) or long.dtype!=np.float32 or not np.isfinite(long).all():
        raise ValueError("102s memory")
    v["long"]=long
    return v
def diagnose(z):
    n=len(z["intent"])
    for k,tail in zip(OUTPUT,SHAPES):
        u=z[k]
        if u.shape!=(n,2,*tail) or not np.isfinite(u).all():raise ValueError(k)
        if k=="prior":continue
        if u.min()<-1e-5:raise ValueError(k)
        if k=="movement":continue
        if u.max()>1.00001:raise ValueError(k)
        if k not in ("warning","loss_if_turned","prob_turn") and not np.allclose(u.sum(-1),1.,atol=4e-5):raise ValueError("sum "+k)
    pair=z["response"].reshape(n,2,2,3,5,5)
    if not np.allclose(pair.sum(-1),z["natural"][:,:,None],atol=4e-5):raise ValueError("counterfactual marginal")
    if not np.allclose(1-z["response"][...,::6].sum(-1),z["prob_turn"],atol=4e-5):raise ValueError("change probability")
def goodness(z,late):
    gr=z["reward"]
    paired=gr[...,4]-gr[...,0]+.5*(gr[...,3]-gr[...,1])
    alarm=z["warning"]
    fees=.15*alarm
    flow=z["movement"]
    added=.08*(flow[...,1]-flow[...,0]+flow[...,2]-flow[...,3])
    change=z["prob_turn"][:,:,:,1]
    event=np.concatenate((np.zeros_like(change[:,:,:1]),change),2)
    cost=.15*z["loss_if_turned"]*event[:,:,:,None]
    out=dict(free_net=paired-fees+added-cost,without_response_cost=paired-fees+added,no_flow=paired-fees-cost)
    def adapt(t):
        if late:t=np.broadcast_to(t.mean(-1,keepdims=True),t.shape)
        return t-t[:,:,:1,:1]
    return {k:adapt(v) for k,v in out.items()},adapt(paired),adapt(alarm)
def accept(q,alarm,incumbent,proposal,ok,strict=True):
    # At 105 the same continuation (continue) is used to compare immediate effects.
    n=len(ok);r=np.arange(n)
    if not np.isin(incumbent,[0,1,2]).all() or not np.isin(proposal,[0,1,2]).all():raise ValueError("action")
    if incumbent[~ok].any() or proposal[~ok].any():raise ValueError("stale action")
    def diff(v):return v[r,:,proposal,0]-v[r,:,incumbent,0]
    lower=np.min if strict else np.mean
    edge=lower(diff(q),axis=1)
    penalty=diff(alarm).mean(1)
    take=ok&(edge>LIMIT)&(penalty<=0.)
    return np.where(take,proposal,incumbent)
def decide(z,baseline,fresh,late):
    if len(fresh)!=len(baseline) or fresh.ndim!=1 or fresh.dtype!=np.bool_:raise ValueError("fresh")
    q,pair,alarm=goodness(z,late)
    choices={}
    for key,m in q.items():
        a,b,_=recommendations(m.mean(1),fresh,late)
        choices[key]=(a,b)
    for key,strict in (("safe_net",True),("mean_gate",False)):
        move=accept(pair,alarm,baseline,choices["free_net"][0],fresh,strict)
        bonus=q["free_net"].mean(1)[np.arange(len(move)),move]
        plan=np.where((bonus.max(1)-bonus[:,0]>LIMIT)&fresh&(~np.full(len(move),late)),bonus.argmax(1),0)
        choices[key]=(move,plan)
    return choices
class Ensemble:
    def __init__(self,folder=MODEL,short=False):
        name="short" if short else "history"
        path=Path(folder)
        self.model=session(path,name+".onnx",read(path/(name+".json")),"onnx")
    def run(self,arg,late):
        data=arguments(arg,late)
        z=dict(zip(OUTPUT,self.model.run(OUTPUT,data)))
        diagnose(z)
        return z
    def batch(self,arg,late):
        groups=[]
        for ix in np.array_split(np.arange(len(arg["x"])),len(arg["x"])//192+1):
            groups.append(self.run({k:arg[k][ix] for k in IN},late))
        return {k:np.concatenate([s[k] for s in groups]) for k in OUTPUT}
