"""Read-only onboard G6 forecasts. NumPy plus g5_option.py, no PyTorch or GPU.

Observe only while a gold round is running with the original PPO. The
alternative branch is a simulator estimate, not a command or a referee.
"""
from pathlib import Path
import numpy as np
from strategy_v2.g5_option import observe,eligible

PATH=Path(__file__).resolve().parent/"results"/"g6"/"gru.npz"
TICKS=(26,34,40,53)
TIMES=(3.90,5.10,6.00,7.95)
ENDS=(3,6,12,18,21)
TERMINAL=("own_first","rival_first","unresolved")
MOTION=("own_first","rival_first","not_pushing_slow","not_pushing_advancing","push_slow","push_advancing")
RIVAL=("own_first","rival_first","not_observed","toward_us","small_axial_motion","toward_rival_goal")


def linear(x,w,b):
    return (x@w.swapaxes(1,2))+b[:,None,:]


def logistic(z):
    return 1./(1.+np.exp(-np.clip(z,-70.,70.)))


def params(path):
    expected={"mean":(3,4,20),"scale":(3,4,20),"temps":(6,),"clock":(3,4,4),
       "embedding.weight":(3,32,24),"embedding.bias":(3,32),
       "history.weight_ih_l0":(3,96,32),"history.bias_ih_l0":(3,96),
       "history.weight_hh_l0":(3,96,32),"history.bias_hh_l0":(3,96),
       "out.weight":(3,27,64),"out.bias":(3,27)}
    with np.load(path,allow_pickle=False) as p:
        if set(p.files)!=set(expected)|{"kind"}:
            raise ValueError("Unexpected G6 artifact schema")
        d=dict(p)
    for key,shape in expected.items():
        if d[key].shape!=shape or not np.isfinite(d[key]).all():
            raise ValueError("Bad parameter "+key)
    if not (d["scale"]>0).all() or not (d["temps"]>0).all():
        raise ValueError("Invalid normalization or temperature")
    if str(d["kind"]) not in ("motion","snapshot","gru"):
        raise ValueError("Unknown architecture")
    return d


def inference(x,p):
    """Vectorized PyTorch-GRU equivalent. Every output uses only its prefix."""
    x=np.asarray(x,np.float32)
    if x.ndim!=3 or x.shape[-1]!=20 or not 1<=x.shape[1]<=4 or not np.isfinite(x).all():
        raise ValueError("Use finite local observations, [batch, 1..4, 20]")
    kind=str(p["kind"])
    h=np.zeros((3,len(x),32),np.float32)
    rows=[]
    for j in range(x.shape[1]):
        v=np.clip((x[None,:,j]-p["mean"][:,None,j])/p["scale"][:,None,j],-5.,5.)
        if kind=="motion":
            v[:,:,4:]=0.
        cat=np.concatenate([v,np.broadcast_to(p["clock"][:,None,j],(3,len(x),4))],axis=-1)
        e=np.tanh(linear(cat,p["embedding.weight"],p["embedding.bias"]))
        if kind=="snapshot":
            h.fill(0.)
        a=linear(e,p["history.weight_ih_l0"],p["history.bias_ih_l0"])
        b=linear(h,p["history.weight_hh_l0"],p["history.bias_hh_l0"])
        r=logistic(a[:,:,:32]+b[:,:,:32])
        z=logistic(a[:,:,32:64]+b[:,:,32:64])
        n=np.tanh(a[:,:,64:]+r*b[:,:,64:])
        h=n+z*(h-n)
        scores=linear(np.concatenate([e,h],-1),p["out.weight"],p["out.bias"])
        parts=[]
        for group,temp in zip(np.split(scores,ENDS,-1),p["temps"]):
            expo=np.exp((group-group.max(-1,keepdims=True))/np.float32(temp))
            parts.append((expo/expo.sum(-1,keepdims=True)).mean(0))
        rows.append(np.concatenate(parts,axis=1))
    return np.stack(rows,axis=1)


def probabilities(values,labels):
    return {k:float(y) for k,y in zip(labels,values)}


class GoldTimeline:
    """Four observed snapshots. Never alter the base policy's control decision."""
    def __init__(self,path=PATH):
        self.weights=params(path)
        if str(self.weights["kind"])!="gru":
            raise ValueError("Expected deployed recurrent network")
        self.reset()

    def reset(self):
        self.positions={}
        self.frames=[]
        self.history={}
        self.last=None
        self.error=None

    def predict(self,history):
        """Input ordered 20-D frames from 3.90 s to the current observation."""
        x=np.asarray(history,np.float32)
        if x.ndim!=2:
            raise ValueError("Provide a chronological matrix")
        p=inference(x[None],self.weights)[0,-1]
        i=len(x)-1
        v=x[i]
        result=dict(time_s=TIMES[i],final=probabilities(p[:3],TERMINAL),
            local=dict(toward_home_mm_600ms=float(v[2]),pushing=bool(v[19]>.5),
                       slow_push_proxy=bool(v[19]>.5 and v[2]<80.),own_strip=int(v[5]),
                       rival_fresh=bool(v[11]>.5),near_rival=bool(v[11]>.5 and v[15]<=455.)))
        if i<3:
            result["by_7_95s"]=probabilities(p[3:6],TERMINAL)
            result["next"]=dict(time_s=TIMES[i+1],travel=probabilities(p[6:12],MOTION),
                                rival=probabilities(p[12:18],RIVAL))
        if i==0 and eligible(x[:1])[0]:
            result["experimental_if_direct"]=dict(final=probabilities(p[18:21],TERMINAL),
                         rival_by_5_10s=probabilities(p[21:27],RIVAL),
                         predicted_win_difference=float(p[18]-p[0]))
        return result

    def tick(self,index,elapsed_s,car,kin,tracks,side,skill,meta):
        if index==0:
            self.reset()
        if self.error or (index not in TICKS and index+4 not in TICKS):
            return None
        if not np.isfinite(elapsed_s) or abs(elapsed_s-index*.15)>=.075:
            self.error="timing"
            self.last=None
            return None
        car=np.asarray(car,np.float32)
        if car.ndim!=1 or car.size<2 or not np.isfinite(car[:2]).all():
            raise ValueError("Invalid pose")
        if index+4 in TICKS:
            self.positions[index]=car[:2].copy()
            return None
        previous=self.positions.pop(index-4,None)
        if previous is None or TICKS.index(index)!=len(self.frames):
            self.error="missing_prefix"
            self.last=None
            return None
        if side not in (0,1):
            raise ValueError("Unknown side")
        frame=observe(car[None],np.asarray(kin,np.float32)[None],np.asarray(tracks,np.float32)[None],
                      np.array([side]),previous[None],np.asarray([skill]),np.asarray(meta,np.float32)[None])[0]
        self.frames.append(frame)
        self.last=self.predict(self.frames)
        self.history[f"{self.last['time_s']:.2f}"]=self.last
        return self.last


def install(policy,path=PATH):
    bot=policy.sprint
    if bot.opponent_source!="camera" or getattr(bot,"action_filter",None) is not None:
        raise ValueError("G6 requires the unmodified camera-mode PPO sprint")
    monitor=GoldTimeline(path)
    def observe_only(car,summary,post,kin,t,chosen,switch):
        try:
            monitor.tick(bot.tick_count,t,car,kin,bot.belief.tracks,bot.side,bot.skills.exec_skill,bot.skills.exec_meta)
        except (ValueError,IndexError,TypeError,FloatingPointError,OverflowError) as exc:
            monitor.last=None
            monitor.error=type(exc).__name__
        return chosen,switch
    bot.action_filter=observe_only
    return monitor
