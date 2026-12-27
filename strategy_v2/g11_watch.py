"""G11 read-only observer for PhaseLivePolicy. Never overrides the command."""
import numpy as np
from strategy_v2.g10_watch import Clock,local,vision,encode
from strategy_v2.g11_policy import Driver,OUT


class Observer:
    def __init__(self,policy,root=OUT,heading_quarters=0):
        bot=policy.sprint
        if bot.opponent_source!="camera" or getattr(bot,"action_filter",None) is not None:
            raise ValueError("Use a single hook with original camera PPO")
        self.policy=policy
        self.clock=Clock(heading_quarters)
        self.net=Driver(root)
        self.reset()
        bot.action_filter=self._observe

    def reset(self):
        self.net.reset()
        self.clock.prev=None
        self.poses={}
        self.hist=[]
        self.bits=[]
        self.previous=None
        self.cmd=None
        self.current=None
        self.tick=None
        self.last=None
        self.readings={}
        self.error=None
        self.touch_error=None

    def _observe(self,car,summary,post,kin,t,chosen,switch):
        bot=self.policy.sprint
        i=bot.tick_count
        if i<11 or i>24 or self.error:
            return chosen,switch
        try:
            if i!=self.tick or abs(t-.15*i)>=.075:
                raise ValueError("Missing or mistimed control tick")
            me=np.asarray(car,np.float32)
            self.poses[i]=me[:2].copy()
            if i<15:
                return chosen,switch
            s=np.asarray([bot.side])
            b=bot.skills
            tr=np.asarray(bot.belief.tracks,np.float32)[None,:,:6]
            x=local(me[None],np.asarray(kin,np.float32)[None],tr,s,self.poses[i-4][None],
                    np.asarray([b.exec_skill]),np.asarray(b.exec_meta,np.float32)[None])
            frame=vision(x,tr,s)
            if i>15:
                obs=encode(i,self.previous,frame,tr,s,np.asarray(self.cmd)[None])
                self.hist.append(obs[0])
                self.bits.append(self.current)
                if self.net.stage==i:
                    aff=b.best_aff[np.array([0,2,10])]
                    eta=np.where(aff[:,0]>.5,aff[:,4],1.e4)
                    st=np.array([*eta,b.exec_skill,chosen,int(switch)],np.float32)
                    recent=self.bits[-5:]
                    bits=None if any(q is None for q in recent) else np.stack(recent)
                    self.last=self.net.observe(i,np.stack(self.hist[-5:]),tr[0],st,int(bot.side),bits)
                    self.readings[i]=self.last
            self.previous=frame
        except (KeyError,ValueError,TypeError,IndexError,AttributeError,OverflowError,FloatingPointError) as exc:
            self.error=str(exc)
            self.last=None
        return chosen,switch

    def command(self,observation,*,touch=None,now_ns=None,**kwargs):
        i=self.policy.sprint.tick_count
        if not self.policy.golden or i==0:
            self.reset()
        self.tick=i
        self.current=None
        self.last=None
        if self.policy.golden and 15<=i<=24:
            try:
                self.current=self.clock.read(touch,now_ns)
                self.touch_error=None if self.current is not None else "No synchronized snapshot"
            except (ValueError,TypeError,IndexError,KeyError,OverflowError) as exc:
                self.touch_error=str(exc)
        result=self.policy.command(observation,**kwargs)
        if self.policy.golden and i<=24:
            self.cmd=[result["vx_m_s"],result["vy_m_s"]]
        return result


def install(policy,root=OUT,*,heading_quarters=0):
    return Observer(policy,root,heading_quarters)
