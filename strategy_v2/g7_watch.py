"""Strictly read-only adapter for the unmodified, camera-only PPO sprint."""
import numpy as np
from strategy_v2.g7_live import G7Diagnostic,BASE
from strategy_v2.g7_intent import Intent
from strategy_v2.g7_options import local,HISTORY


class Observer:
    def __init__(self,root=BASE):
        self.model=G7Diagnostic(root)
        self.skill=Intent(root)
        self.reset()

    def reset(self):
        self.previous={}
        self.frames=[]
        self.last=None
        self.error=None

    def tick(self,i,t,car,kin,tracks,side,skill,meta):
        if i==0:
            self.reset()
        if self.error or (i not in HISTORY and i+4 not in HISTORY):
            return None
        if not np.isfinite(t) or abs(t-.15*i)>=.075:
            self.error="timing"
            return None
        v=np.asarray(car,np.float32)
        if side not in (0,1) or v.ndim!=1 or len(v)<2 or not np.isfinite(v[:2]).all():
            raise ValueError("Invalid car state")
        if i in HISTORY:
            prev=self.previous.pop(i-4,None)
            if prev is None or len(self.frames)!=HISTORY.index(i):
                self.error="missing_prefix"
                return None
            self.frames.append(local(v[None],np.asarray(kin,np.float32)[None],np.asarray(tracks,np.float32)[None],
                   np.array([side]),prev[None],np.array([skill]),np.asarray(meta,np.float32)[None])[0])
        if i+4 in HISTORY:
            self.previous[i]=v[:2].copy()
        if i==HISTORY[-1]:
            self.last=self.model.predict(self.frames)
            if self.last["eligible"]:
                self.last["skill"]=self.skill.predict(self.frames)
            return self.last
        return None


def install(policy,root=BASE):
    bot=policy.sprint
    if bot.opponent_source!="camera" or getattr(bot,"action_filter",None) is not None:
        raise ValueError("Use unmodified camera PPO")
    observer=Observer(root)
    def read_local(car,summary,post,kin,t,chosen,switch):
        try:
            observer.tick(bot.tick_count,t,car,kin,bot.belief.tracks,bot.side,bot.skills.exec_skill,bot.skills.exec_meta)
        except (ValueError,IndexError,TypeError,FloatingPointError,OverflowError) as e:
            observer.last=None
            observer.error=type(e).__name__
        return chosen,switch
    bot.action_filter=read_local
    return observer
