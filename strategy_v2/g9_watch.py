"""Read-only observer for the existing camera PPO + M294 Reader.snapshot contract."""
from pathlib import Path
import json
import numpy as np
from strategy_v2.g7_options import local
from strategy_v2.g8_inputs import SKILLS,vision
from strategy_v2.g9_live import BASE,FourFace,packet_bits,MAX_AGE,STEPS


class Observer:
    """Use command() in place of policy.command(). Never modifies policy decisions."""
    def __init__(self,policy,root=BASE,yaw_quarters=0):
        bot=policy.sprint
        if bot.opponent_source!="camera" or getattr(bot,"action_filter",None) is not None:
            raise ValueError("Use one hook with camera-mode PPO")
        if yaw_quarters not in range(4):
            raise ValueError("Need fixed orientation as integer quarter turns from field +X")
        self.policy=policy
        self.model=FourFace(root)
        self.yaw=yaw_quarters
        self.limits=json.loads((Path(root)/"warning.json").read_text("utf8"))["fused"]
        self.clear()
        bot.action_filter=self._observe

    def clear(self):
        self.pose=None
        self.frames=[]
        self.pads={}
        self.commands={}
        self.readings={}
        self.last=None
        self.last_sample=None
        self.error=None
        self.state=None
        self.tick=None
        self.proposal=None

    def _ingest(self,i,frame,now):
        """Look back 150 ms even if USB is faster. Use only still-valid packets."""
        prev=self.last_sample
        self.last_sample=None
        self.pads[i]=None
        if type(now) is not int or now<0:
            raise ValueError("Missing CLOCK_BOOTTIME")
        bits=packet_bits(frame,now,self.yaw)
        faces=frame["faces"]
        names=tuple(a.get("name") for a in faces)
        if names!=("front","left","rear","right"):
            raise ValueError("Sensor order")
        stamp=faces[0]["sample_ns"]
        if any(f["sample_ns"]!=stamp for f in faces) or stamp<0 or (prev and stamp<=prev[0]):
            raise ValueError("Stale touch stream")
        age=max(max(float(f["age_ms"]) for f in faces),(now-stamp)/1.e6)
        self.last_sample=(stamp,now,age,bits)
        good=[]
        for sample in (prev,self.last_sample):
            if sample is None:
                continue
            ts,recv,old,v=sample
            elapsed=(now-recv)/1.e6
            delay=(now-ts)/1.e6
            if elapsed>=0 and 100.<=delay<=MAX_AGE and old+elapsed<=MAX_AGE:
                good.append((abs(delay-150.),v))
        if good:
            self.pads[i]=min(good,key=lambda a:a[0])[1]

    def _observe(self,car,summary,post,kin,t,chosen,switch):
        bot=self.policy.sprint
        i=bot.tick_count
        if not 8<=i<=40 or i%4:
            return chosen,switch
        try:
            if self.tick!=i or (i>8 and self.pose is None) or abs(t-.15*i)>=.075:
                raise ValueError("Timing")
            me=np.asarray(car,np.float32)
            prev=self.pose
            self.pose=me[:2].copy()
            if i==8:
                return chosen,switch
            b=bot.skills
            s=np.asarray([bot.side])
            tr=np.asarray(bot.belief.tracks,np.float32)[None]
            x=local(me[None],np.asarray(kin,np.float32)[None],tr,s,prev[None],np.asarray([b.exec_skill]),
                    np.asarray(b.exec_meta,np.float32)[None])
            self.frames.append((i,vision(x,tr,s)[0]))
            if i<20:
                return chosen,switch
            self.last=None
            if i in (20,24):
                aff=b.best_aff[np.array(SKILLS)]
                eta=np.where(aff[:,0]>.5,aff[:,4],1.e4)
                self.state=np.array([*eta,b.exec_skill,chosen,int(switch)],np.float32)
            if [r[0] for r in self.frames[-3:]]!=[i-8,i-4,i]:
                raise ValueError("Missing camera history")
            pads=[self.pads.get(k) for k in range(i-3,i+1)]
            if any(p is None for p in pads):
                raise ValueError("Missing or expired touch")
            history=[r[1] for r in self.frames[-3:]]
            cmd=[self.commands[k] for k in range(i-4,i)]
            out=self.model.estimate(i,history,self.state,bot.side,cmd,pads)
            out["alerts"]={k:bool(out["estimates"][k]>=v["cut"]) for k,v in self.limits.items()}
            if self.proposal is None and i<=24 and out["advice"]!="ppo":
                self.proposal=(i,out["advice"])
            out["first_request"]=self.proposal
            self.last=out
            self.readings[i]=out
            self.error=None
        except (KeyError,ValueError,TypeError,IndexError,AttributeError,OverflowError,FloatingPointError) as e:
            self.error=str(e)
            self.last=None
        return chosen,switch

    def command(self,observation,*,touch=None,now_ns=None,**kwargs):
        i=self.policy.sprint.tick_count
        if not self.policy.golden or i==0:
            self.clear()
        self.tick=i
        if self.policy.golden and 16<=i<=40:
            try:
                self._ingest(i,touch,now_ns)
            except (ValueError,TypeError,IndexError,KeyError,OverflowError) as e:
                self.error=str(e)
                self.last=None
        result=self.policy.command(observation,**kwargs)
        if self.policy.golden and 16<=i<=40:
            self.commands[i]=[result["vx_m_s"],result["vy_m_s"]]
        if i>40 or result["action"]=="stop":
            self.last=None
        return result


def install(policy,root=BASE,*,yaw_quarters=0):
    return Observer(policy,root,yaw_quarters)
