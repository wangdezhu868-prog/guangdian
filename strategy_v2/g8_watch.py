"""Read-only GoldReadout integration with camera-mode PhaseLivePolicy."""
import numpy as np
from strategy_v2.g7_options import local
from strategy_v2.g8_inputs import SKILLS,STEPS,vision
from strategy_v2.g8_live import BASE,GoldReadout


class Observer:
    def __init__(self,root=BASE):
        self.model=GoldReadout(root)
        self.reset()

    def reset(self):
        self.pose=None
        self.frames=[]
        self.readings={}
        self.last=None
        self.error=None
        self.last_tick=None

    def tick(self,i,t,car,kin,tracks,side,b,chosen,switch):
        if i==0:
            self.reset()
        if self.error or not 8<=i<=STEPS[-1] or i%4:
            return None
        if not np.isfinite(t) or abs(t-.15*i)>=.075:
            self.error="timing"
            self.last=None
            return None
        if (i==8 and self.last_tick is not None) or (i>8 and self.last_tick!=i-4):
            self.error="missing_prefix"
            self.last=None
            return None
        me=np.asarray(car,np.float32)
        if side not in (0,1) or me.ndim!=1 or len(me)<2 or not np.isfinite(me[:2]).all():
            raise ValueError("Invalid pose")
        prev=self.pose
        self.pose=me[:2].copy()
        self.last_tick=i
        if i==8:
            return None
        s=np.array([side])
        tr=np.asarray(tracks,np.float32)[None]
        basic=local(me[None],np.asarray(kin,np.float32)[None],tr,s,prev[None],np.array([b.exec_skill]),
                    np.asarray(b.exec_meta,np.float32)[None])
        self.frames.append(vision(basic,tr,s)[0])
        if i<20:
            return None
        state=None
        if i==20:
            aff=b.best_aff[np.array(SKILLS)]
            eta=np.where(aff[:,0]>.5,aff[:,4],1.e4)
            state=np.array([*eta,b.exec_skill,chosen,int(switch)],np.float32)
        self.last=self.model.predict(i,self.frames[-3:],state)
        self.readings[i]=self.last
        return self.last


def install(policy,root=BASE):
    bot=policy.sprint
    if bot.opponent_source!="camera" or getattr(bot,"action_filter",None) is not None:
        raise ValueError("Use a single hook and the original camera PPO")
    obs=Observer(root)
    def monitor(car,summary,post,kin,t,chosen,switch):
        try:
            obs.tick(bot.tick_count,t,car,kin,bot.belief.tracks,bot.side,bot.skills,chosen,switch)
        except (ValueError,IndexError,TypeError,FloatingPointError,OverflowError,AttributeError) as exc:
            obs.last=None
            obs.error=type(exc).__name__
        return chosen,switch
    bot.action_filter=monitor
    return obs
