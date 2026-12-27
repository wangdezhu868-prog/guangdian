"""Read-only, two-time gold-sprint diagnostic. Runtime dependencies: NumPy only.

The estimates are for the default PPO continuation given a live round.
Never use them to infer the official score or as a mandatory switch.
"""
import json
from pathlib import Path

import numpy as np
from strategy_v2.g5_option import FEATURES,observe

DEFAULT=Path(__file__).resolve().parent/"results"/"g5"/"probe.json"
CLASSES=("own_first","rival_first","unresolved_at_7.95")
SLOTS={34:"5.10",40:"6.00"}


def parameters(row):
    if row["cols"]!=list(range(len(FEATURES))):
        raise ValueError("Unexpected observation order")
    result=[]
    for key,shape in (("mean",(20,)),("scale",(20,)),("coef",(3,20)),("bias",(3,))):
        arr=np.asarray(row[key],dtype=np.float64)
        if arr.shape!=shape or not np.isfinite(arr).all():
            raise ValueError("Invalid "+key)
        result.append(arr)
    if (result[1]<=0.).any():
        raise ValueError("Invalid scale")
    return tuple(result)


class GoldWatch:
    """Attach only to an unmodified PPO sprint or call predict independently."""
    def __init__(self,path=DEFAULT):
        data=json.loads(Path(path).read_text(encoding="utf8"))
        if tuple(data["features"])!=FEATURES or tuple(data["classes"])!=CLASSES:
            raise ValueError("GoldWatch parameter schema mismatch")
        self.models={k:parameters(data["models"][v]["full"]) for k,v in SLOTS.items()}
        self.reset()

    def reset(self):
        self.previous={}
        self.history={}
        self.last=None
        self.error=None

    def predict(self,seconds,features):
        """Predict from a 20-value local feature vector observed at 5.10 or 6.00 s."""
        t=float(seconds)
        if not np.isfinite(t):
            raise ValueError("Invalid time")
        tick=round(t/.15)
        if tick not in SLOTS or abs(t-.15*tick)>.0001:
            raise ValueError("Forecast available only at 5.10 and 6.00 seconds")
        x=np.asarray(features,dtype=np.float64)
        if x.shape!=(len(FEATURES),) or not np.isfinite(x).all():
            raise ValueError("Expected 20 finite local features")
        mean,scale,weights,bias=self.models[tick]
        with np.errstate(over="raise",invalid="raise",under="ignore"):
            logits=weights@((x-mean)/scale)+bias
            prob=np.exp(logits-logits.max())
            prob/=prob.sum()
        return dict(time_s=float(SLOTS[tick]),horizon_s=7.95,own_first=float(prob[0]),
                    rival_first=float(prob[1]),unresolved=float(prob[2]))

    def tick(self,index,elapsed_s,car,kin,tracks,side,skill,meta):
        """Call on the normal 150 ms control clock only while gold is active.

        Pose and detection units are mm in the V2 field frame. At ticks 30/36
        save our own position. At ticks 34/40 evaluate the corresponding model.
        Missing/tardy samples produce no new prediction.
        """
        if index==0:
            self.reset()
        if index not in (30,34,36,40):
            return None
        if index in SLOTS:
            self.last=None
        if not np.isfinite(elapsed_s) or abs(elapsed_s-index*.15)>=.075:
            self.error="timing"
            return None
        car=np.asarray(car,np.float32)
        if car.ndim!=1 or car.size<2 or not np.isfinite(car[:2]).all():
            raise ValueError("Invalid local pose")
        if index in (30,36):
            self.previous[index]=car[:2].copy()
            return None
        prev=self.previous.pop(index-4,None)
        if prev is None:
            self.error="missing_pose"
            return None
        if side not in (0,1):
            raise ValueError("Unknown side")
        x=observe(car[None],np.asarray(kin,np.float32)[None],np.asarray(tracks,np.float32)[None],
            np.array([side]),prev[None],np.asarray([skill]),np.asarray(meta,np.float32)[None])
        message=self.predict(float(SLOTS[index]),x[0])
        self.error=None
        self.history[SLOTS[index]]=message.copy()
        self.last=message
        return message


def install(policy,path=DEFAULT):
    """Return an observer, forwarding PPO's chosen action and switch flag exactly."""
    bot=policy.sprint
    if bot.opponent_source!="camera" or getattr(bot,"action_filter",None) is not None:
        raise ValueError("Attach to a camera-only default PPO sprint with no action override")
    watch=GoldWatch(path)
    def observe_only(car,summary,post,kin,t,chosen,switch):
        try:
            watch.tick(bot.tick_count,t,car,kin,bot.belief.tracks,bot.side,
                       bot.skills.exec_skill,bot.skills.exec_meta)
        except (ValueError,IndexError,TypeError,FloatingPointError,OverflowError) as exc:
            watch.last=None
            watch.error=type(exc).__name__
        return chosen,switch
    bot.action_filter=observe_only
    return watch
