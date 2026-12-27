"""Read-only bridge from PhaseLivePolicy and M294 Reader snapshots to the G10 diagnostics."""
import json
from pathlib import Path
import numpy as np
from strategy_v2.g9_live import packet_bits,MAX_AGE
from strategy_v2.g8_live import read_model,predict
from strategy_v2.g7_options import local
from strategy_v2.g10_live import OUT,Streaming
from strategy_v2.g10_inputs import TIMES,BINARY,vision,encode,pads,EVENT
from strategy_v2.g10_window import recent
from strategy_v2.g10_lane import lane


def field_pads(frame,now_ns,heading_quarters=0):
    """Field X right, Y down. Heading is clockwise quarter-turns from +X."""
    if type(heading_quarters) is not int or heading_quarters not in range(4):
        raise ValueError("Invalid fixed heading")
    values=packet_bits(frame,now_ns)
    names=tuple(a.get("name") for a in frame["faces"])
    if names!=("front","left","rear","right"):
        raise ValueError("Face ordering")
    return np.roll(values[[0,3,2,1]],heading_quarters)


class Clock:
    def __init__(self,heading_quarters):
        if type(heading_quarters) is not int or heading_quarters not in range(4):
            raise ValueError("Invalid fixed heading")
        self.turns=heading_quarters
        self.prev=None

    def read(self,frame,now_ns):
        prior=self.prev
        self.prev=None
        if type(now_ns) is not int or now_ns<0:
            raise ValueError("Missing CLOCK_BOOTTIME")
        current=field_pads(frame,now_ns,self.turns)
        faces=frame["faces"]
        sample=faces[0]["sample_ns"]
        if sample<0 or any(a["sample_ns"]!=sample for a in faces) or prior and sample<=prior[0]:
            raise ValueError("Repeated or inconsistent sensor timestamp")
        age=max(max(float(a["age_ms"]) for a in faces),(now_ns-sample)/1.e6)
        self.prev=(sample,now_ns,age,current)
        choices=[]
        for item in (prior,self.prev):
            if item is None:
                continue
            stamp,recv,age,v=item
            elapsed=(now_ns-recv)/1.e6
            delay=(now_ns-stamp)/1.e6
            if elapsed>=0. and 100.<=delay<=MAX_AGE and age+elapsed<=MAX_AGE:
                choices.append((abs(delay-150.),v))
        return min(choices,key=lambda row:row[0])[1] if choices else None


class Hybrid:
    """5-frame contact forest plus GRU; optional post-hoc opponent geometry estimates."""
    def __init__(self,root=OUT,with_lane=False):
        root=Path(root)
        self.stream=Streaming(root)
        self.limits=json.loads((root/"window.json").read_text("utf8"))["limits"]
        self.window={m:read_model(root/("window_"+m+".npz")) for m in ("vision","fused")}
        self.extra={k:read_model(root/(k+".npz")) for k in ("lane","event")} if with_lane else {}
        self.reset()

    def reset(self):
        self.stream.reset()
        self.x=[]
        self.readings=[]

    def step(self,t,visual,side,field_bits=None,tracks=None):
        if self.extra and (np.shape(tracks)!=(32,6) or not np.isfinite(tracks).all()):
            raise ValueError("Need current camera tracks")
        est=self.stream.step(t,visual,side,field_bits)
        self.x.append(np.asarray(visual,np.float32).copy())
        self.readings.append(None if field_bits is None else np.asarray(field_bits).copy())
        if est is None:
            return None
        rows=np.asarray(self.x[-5:])[None]
        last=self.readings[-5:]
        contact="vision"
        z=rows
        if all(p is not None for p in last):
            contact="fused"
            z=np.concatenate([z,pads(np.asarray(last)[None],np.array([side]))],-1)
        out=recent(z,self.window[contact])[0]
        est["contact_mode"]=contact
        est["estimates"].update(dict(zip(BINARY[:6],out.tolist())))
        est["alerts"]={k:bool(est["estimates"][k]>=v) for k,v in self.limits[contact].items()}
        if self.extra:
            x=lane(rows,np.asarray(tracks)[None],np.array([side]))
            p=predict(x,self.extra["event"])[0]
            y=predict(x,self.extra["lane"])[0]
            est["experimental"]=dict(event=dict(zip(EVENT,p.tolist())),
                      p_y_ge_1000_given_single_half=float(y[1]))
        return est


class Observer:
    def __init__(self,policy,root=OUT,heading_quarters=0,with_lane=False):
        bot=policy.sprint
        if bot.opponent_source!="camera" or getattr(bot,"action_filter",None) is not None:
            raise ValueError("Use a single hook with original camera PPO")
        self.policy=policy
        self.clock=Clock(heading_quarters)
        self.net=Hybrid(root,with_lane)
        self.reset()
        bot.action_filter=self._observe

    def reset(self):
        self.net.reset()
        self.clock.prev=None
        self.poses={}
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
        if i<8 or i>TIMES[-1] or self.error:
            return chosen,switch
        try:
            if i!=self.tick or abs(t-.15*i)>=.075:
                raise ValueError("Missing or mistimed control tick")
            me=np.asarray(car,np.float32)
            self.poses[i]=me[:2].copy()
            if i<12:
                return chosen,switch
            s=np.asarray([bot.side])
            b=bot.skills
            tr=np.asarray(bot.belief.tracks,np.float32)[None,:,:6]
            x=local(me[None],np.asarray(kin,np.float32)[None],tr,s,self.poses[i-4][None],
                    np.asarray([b.exec_skill]),np.asarray(b.exec_meta,np.float32)[None])
            frame=vision(x,tr,s)
            if i>12:
                obs=encode(i,self.previous,frame,tr,s,np.asarray(self.cmd)[None])
                self.last=self.net.step(i,obs[0],int(bot.side),self.current,tr[0])
                if self.last is not None:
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
        if self.policy.golden and 12<=i<=TIMES[-1]:
            try:
                self.current=self.clock.read(touch,now_ns)
                self.touch_error=None if self.current is not None else "No synchronized snapshot"
            except (ValueError,TypeError,IndexError,KeyError,OverflowError) as exc:
                self.touch_error=str(exc)
        result=self.policy.command(observation,**kwargs)
        if self.policy.golden and i<=TIMES[-1]:
            self.cmd=[result["vx_m_s"],result["vy_m_s"]]
        return result


def install(policy,root=OUT,*,heading_quarters=0,with_lane=False):
    return Observer(policy,root,heading_quarters,with_lane)
