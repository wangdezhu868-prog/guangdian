"""GPU rollouts. Shared NumPy high-level decisions at sparse tactical windows."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
import warp as wp

from strategy_v2 import mini_lane as lane
from .actor import Options, GOLD
from . import ACTIONS
from ..planner.lookup import eligible


class Intervention:
    def __init__(self,actor,rng,golden):
        self.actor,self.rng,self.golden=actor,rng,golden
        self.options={}
        self.picks={}
        self.events={}

    @contextmanager
    def install(self,g,env):
        self.env=env
        half=env.n//2
        self.learn=np.arange(env.n)>=half
        self.sides=env.side
        self.mirror=np.array([r=="self" for _,r,_ in env.rows])
        self.counters={}
        if not self.golden:
            # A period decision, before play. Mode -1 is the original
            # passthrough of feint_motion._steer. It preserves BR2's own route,
            # waypoint and switch semantics, including the late-game calls.
            self.families={int(i):self.actor.controller(self.rng) for i in np.flatnonzero(self.learn)}
            override=torch.zeros_like(g.code,dtype=torch.bool)
            ids=[2*i+int(env.side[i]) for i,v in self.families.items() if v]
            if self.actor.controller():
                ids.extend(2*i+1-int(env.side[i]) for i in np.flatnonzero(self.mirror))
            override[ids]=True
            base=g.control
            def control(*args):
                mode,wing=base(*args)
                return torch.where(override,-1,mode),wing
            with patch.object(g,"control",control):
                yield
            return
        for i in np.flatnonzero(self.learn):
            self.picks[i]=self.actor.select(None,[True,True],self.rng,True)
        with gold_plans(g,env,self.picks) as self.counters:
            yield

    def __call__(self,g,t,slots,age,cmd):
        if self.golden or t>=lane.END+lane.TIMEOUT:
            return
        a,b=g.arena,g.skills
        fresh=self.env.fresh[t]
        if not fresh.any() and not any(p.continuing for p in self.options.values()):
            return
        for other in (False,True):
            if other and not self.mirror.any():
                continue
            idx=(slots[0],1-slots[1]) if other else slots
            sides=1-self.sides if other else self.sides
            allowed=self.mirror if other else self.learn
            active={i for (s,i),p in self.options.items() if s==other and p.continuing}
            orig=cmd[idx]
            car=wp.to_torch(a.cars_v2)[idx]
            cargo=wp.to_torch(b.exec_meta)[idx][:,5]
            packed=torch.cat([car,orig,age[:,None],cargo[:,None]],1)
            host=packed.cpu().numpy()
            req=host[:,7:9].copy()
            if fresh.any() and t<lane.END:
                frame=wp.to_torch(a.detections)[idx].cpu().numpy()
                ok,_=eligible(host[:,:7],req,frame,sides,approach=True)
                guard=(host[:,6]>.5)&((host[:,2]-1500)*(1-2*sides)<0)
                if t==0:
                    guard|=np.where(sides==0,host[:,0],3000-host[:,0])<640
                for i in np.flatnonzero(allowed&(ok|guard)&fresh):
                    if (other,i) not in self.options:
                        self.options[other,i]=Options(int(sides[i]),self.actor,rng=None if other else self.rng)
                    obj=self.options[other,i]
                    if (ok[i] and "plate" not in obj.used) or (guard[i] and (t==0 or "guard" not in obj.used)):
                        active.add(i)
            else:
                frame=None
            if not active:
                continue
            for i in sorted(active):
                p=self.options[other,i]
                c=host[i,:7]
                kin=(*c[2:6],float(host[i,9])) if c[6]>.5 else (-1.,-1.,0.,0.,99.)
                req[i]=p.step(t,c,kin,req[i],frame[i] if frame is not None else None,bool(fresh[i]),bool(host[i,10]))
            out=torch.as_tensor(req,device=g.device)
            cmd[idx]=out
            g.prev_cmd[2*idx[0]+idx[1]]=out

    def finish(self,g,env):
        a=g.arena
        for arr in (a.q0,a._colors,a._values,a.dr_params,a.dr_delay,env.grip,env.schedule):
            x=arr.numpy().reshape(2,env.n//2,-1)
            if not np.array_equal(x[0],x[1]):
                raise RuntimeError("unpaired initial conditions or domain")
        if self.golden:
            inserted,switches,blitz=self.counters.cpu().numpy().T
            for i,v in self.picks.items():
                self.events[int(i)]=dict(action=GOLD[v],inserted=int(inserted[i]),switches=int(switches[i]),
                                         blitz_ticks=int(blitz[i]))
        else:
            for i,family in self.families.items():
                self.events[i]=dict(family=family,choices=[])
            for (other,i),p in self.options.items():
                if not other:
                    self.events[int(i)].update(action=p.chosen,start=p.start,applied=p.changed,
                                             protected=p.protected,matched=p.matches,
                                             choices=[ACTIONS[j] for _,_,j in p.transitions])


@contextmanager
def gold_plans(g,env,picks):
    """Replicate observations only. The third slice is pinned mini_plan mode 2.

    Prefix slices are inactive. No replicated worlds or changed opponent plans.
    """
    from strategy_v2.mini_plan_warp import plans
    n=env.n
    a,b=g.arena,g.skills
    dev=str(a.dev)
    enabled=torch.tensor([picks.get(i,1)==0 for i in range(n)],device=dev)
    side=torch.as_tensor(env.side,device=dev,dtype=torch.long)
    slots=(torch.arange(n,device=dev),side)
    stats=torch.zeros((n,3),device=dev,dtype=torch.int32)
    old=b.evaluate
    execute=b.execute
    buffers={}
    def padded(key,x):
        if key not in buffers:
            buffers[key]=wp.zeros((3*n,*x.shape[1:]),dtype=x.dtype,device=a.dev)
        buf=buffers[key]
        wp.copy(buf,x,dest_offset=x.size*2)
        return buf
    outputs=[wp.empty((3*n,*shape),dtype=kind,device=a.dev)
             for shape,kind in (((64,),float),((64,12),float),((64,6),float),((64,),int))]
    scores,routes,aff,_=[wp.to_torch(x)[2*n:] for x in outputs]
    def evaluate(cars,tracks,summary,kin,ticks,active,golden=False):
        result=old(cars,tracks,summary,kin,ticks,active,golden=golden)
        state=[padded(i,x) for i,x in enumerate((env.seats,cars,tracks,summary,kin,ticks,active))]
        wp.launch(plans,(3*n,64),[n,*state,*outputs],device=a.dev)
        alt,which=scores.max(1)
        score=wp.to_torch(b.best_score)
        key=(*slots,10)
        improve=enabled&(alt>score[key]+.0001)&wp.to_torch(active).bool()
        stats[:,0]+=improve
        score[key]=torch.where(improve,alt,score[key])
        phase=wp.to_torch(b.best_pphase)
        phase[key]=torch.where(improve,3,phase[key])
        for dst,src in ((b.best_route,routes),(b.best_aff,aff)):
            d=wp.to_torch(dst)
            d[key]=torch.where(improve[:,None],src[slots[0],which],d[key])
        return result
    def act(cars,kin,ticks,active,mask,chosen,switch,cmd):
        skill=wp.to_torch(b.exec_skill)[slots]
        phase=wp.to_torch(b.exec_phase)[slots]
        pp=wp.to_torch(b.exec_pphase)[slots]
        sk=wp.to_torch(chosen)[slots].long()
        ok=wp.to_torch(b.best_aff)[(*slots,sk.clamp(0,11),0)]>.5
        valid=(sk>=0)&(sk<12)&ok
        route=wp.to_torch(b.exec_route)[slots]
        near=(route-wp.to_torch(cars)[slots][:,None,:2]).square().sum(-1)<34.**2
        indices=torch.arange(6,device=dev)[None]
        actual=torch.where(~near&(indices>=phase[:,None]),indices,6).amin(-1)
        now=wp.to_torch(ticks)*.005
        stall=wp.to_torch(b.exec_stall)[slots]
        stalled=(now-stall[:,0]>1.35)&((stall[:,1:]-wp.to_torch(cars)[slots][:,:2]).square().sum(1)<35.**2)
        alive=(skill>=0)&(phase<6)&~stalled&(now<wp.to_torch(b.exec_meta)[slots][:,1])
        busy=(actual>=pp)&(actual<6)&(pp<5)&alive
        prior=wp.to_torch(switch)
        flags=prior[slots]
        change=enabled&valid&(sk!=skill)&~busy&alive&(a._controls%2==0)
        keep=enabled&busy
        stats[:,1]+=change&(flags==0)&wp.to_torch(active).bool()
        # Do not mutate the actor's original switch request.
        new=prior.clone()
        new[slots]=torch.where(keep,0,torch.where(change,1,flags))
        result=execute(cars,kin,ticks,active,mask,chosen,wp.from_torch(new),cmd)
        stats[:,2]+=(wp.to_torch(b.exec_skill)[slots]==10)&wp.to_torch(active).bool()
        return result
    with patch.object(b,"evaluate",evaluate),patch.object(b,"execute",act):
        yield stats
