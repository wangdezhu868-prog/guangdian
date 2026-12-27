"""V3 adapters on the pinned whole294 + MatchRunner MuJoCo Warp arena.

No alteration to the physics solver, opponents, referee or historical files.
The exposure bridge deliberately keeps its own immutable previous frame.
"""
from argparse import Namespace
from contextlib import contextmanager
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
import warp as wp

from strategy_v2 import arena_v2 as ar
from strategy_v2.mini_dispatch_gpu import check_resources
from strategy_v2.mini_motion import apply_motion
from strategy_v2.mini_lane_motion import clocks
from strategy_v2.mini_gmr_kernels import apply as gmr
from . import BUDGET, layout


@wp.kernel(enable_backward=False)
def brake(velocity:wp.array2d(dtype=float), force:wp.array2d(dtype=float),
          dr:wp.array2d(dtype=float), grip:wp.array2d(dtype=float), seats:wp.array(dtype=int)):
    # Adapt mini_grip_kernel.constrain. A scale >1 modifies saturation too.
    w = wp.tid()
    s = seats[w]
    j = 2*s
    for i in range(2):
        f = force[w,j+i]
        local = wp.where(i==s,f,-f)
        if f*velocity[w,j+i]<0.0:
            rate = grip[w,2*i+wp.where(local>0.,0,1)]
            cap = 1.8*1.8*dr[w,3]*wp.where(i==1,dr[w,2],1.)
            force[w,j+i] = wp.clamp(f*rate,-cap*rate,cap*rate)


def setup(*,prechecked=False):
    print("resources",check_resources(startup=not prechecked),flush=True)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_per_process_memory_fraction(.42)
    from strategy_v2.stable294_guarded import install
    info=install()
    wp.config.log_level=wp.LOG_WARNING
    print("GPU",torch.cuda.get_device_name(),flush=True)
    return info


class Domain:
    def __init__(self,rows,domain,calibration=None):
        self.rows=rows
        self.n=len(rows)
        self.side=np.asarray([s for _,_,s in rows],np.int32)
        self.seats=wp.array(self.side,dtype=int,device="cuda:0")
        self.seeds=np.asarray([seed for seed,_,_ in rows],np.int32)
        keys,idx=np.unique(self.seeds,return_inverse=True)
        # Same per-board tape, independent of seat, method, opponent and result.
        # Per-board RNGs make equal seeds invariant to the chosen batch size.
        rngs=[np.random.default_rng(int(key)+20271) for key in keys]
        force=np.stack([rng.uniform(.75,1.05,4) for rng in rngs])
        if domain=="brake80":
            force.fill(.8)
        cfg=calibration or {}
        if calibration and domain!="brake80":
            force*=np.array([cfg["brake_scale"][k] for k in "FBLR"])
        self.grip=wp.array(force[idx].astype("f"),dtype=float,device="cuda:0")
        # Bias is in the field frame; reflect X for the white seat.
        noise=np.stack([rng.normal(0.,5.,2) for rng in rngs]).clip(-15.,15.)
        bias=noise[idx].copy()
        bias[:,0]*=1-2*self.side
        self.bias=torch.as_tensor(bias,device="cuda",dtype=torch.float32)
        delay=max(cfg.get("vision_delay_ms",{"nominal":85.}).values())
        self.delays=np.stack([rng.uniform(-28.,48.,800) for rng in rngs],1)+delay
        # Each camera exposure is dated once. A delayed exposure remains
        # available on the following tick unless superseded by a newer one.
        self.stamp=delivery(self.delays[:,idx])
        self.fresh=np.diff(self.stamp,axis=0,prepend=-1)>0
        self.late=torch.as_tensor((self.stamp<np.arange(800)[:,None]),device="cuda")
        tape=clocks(self.seeds,"noise")
        if calibration:
            # Decision-ready to end-of-write time. MCU samples on the same parity.
            jitter=np.stack([rng.uniform(-3.,3.,800) for rng in rngs])[idx]
            cycles=np.ceil(np.maximum(0.,cfg["communication_delay_ms"]+jitter)/10).astype(np.int32)
            tape[:,2:]=np.minimum(28,2*cycles)+tape[:,1:2]
        self.schedule=wp.array(tape,dtype=int,device="cuda:0")
        self.calls=0

    def create(self,kind):
        from strategy_v2.stable294_guarded import guard_layout
        original=wp.launch
        def augment(*args,**kwargs):
            result=original(*args,**kwargs)
            kernel=args[0] if args else kwargs["kernel"]
            if kernel is ar._drive_v2:
                self.calls+=1
                data=args[2] if len(args)>2 else kwargs["inputs"]
                original(brake,self.n,[data[0],data[1],data[4],self.grip,self.seats],device=kwargs["device"])
            return result
        with patch.object(wp,"launch",augment):
            g=kind(self.n,shared_localization=True)
        guard_layout(g.arena)
        if not self.calls:
            raise RuntimeError("uncaptured force")
        return g

    @contextmanager
    def connect(self,g,callback):
        a=g.arena
        n=a.n
        seat=torch.as_tensor(self.side,device="cuda",dtype=torch.long)
        slots=torch.arange(n,device="cuda"),seat
        cmd=wp.to_torch(a.cmd).view(n,2,2)
        cars=wp.to_torch(a.cars_v2)
        det=wp.to_torch(a.detections)
        modes=np.eye(2,dtype=np.int32)[self.side]
        modes[[role=="self" for _,role,_ in self.rows]]=1
        mem=wp.zeros((n,8),dtype=float,device=a.dev)
        counts=wp.zeros((n,9),dtype=int,device=a.dev)
        prior=wp.zeros((n,2),dtype=float,device=a.dev)
        obs=a.observe
        prev=[None,None]
        raw=[None,None]
        # mini_optics_warp._update_belief_kernel reads ticks only to detect an
        # exposure and choose front/rear. At tick 30 _new_frame is false.
        # Keep the actual simulation, native opponent and motion clocks intact.
        belief=g.belief
        update=belief.update
        buffers=[wp.to_torch(v) for v in (belief.tracks,belief.misses,belief.prev_opp,
                                           belief.aux,belief.summary)]
        rival=slots[0],1-seat
        issued=np.where(self.fresh,30*self.stamp,30).astype(np.int32)
        t0=np.arange(len(issued))
        nominal=np.where((t0==0)|(3*t0//4!=3*(t0-1)//4),30*t0,30)
        shifted=(issued!=nominal[:,None]).any(axis=1)
        clock=torch.as_tensor(issued,device="cuda")
        exposure_xy=None

        def delivered_belief(cars_v2,detections,ticks,active,dt_control=.15):
            t=a._controls
            if not shifted[t]:
                return update(cars_v2,detections,ticks,active,dt_control)
            # The kernel uses one tick per world, but the two seats have
            # different cameras. Advanced indexing copies each seat's state.
            # The kernel reads/writes only its own seat. Each retained state
            # therefore advances exactly once, including confidence decay.
            before=[buf[slots] for buf in buffers]
            update(cars_v2,detections,ticks,active,dt_control)
            opponent=[buf[rival] for buf in buffers]
            for buf,old in zip(buffers,before):
                buf[slots]=old
            local=wp.to_torch(cars_v2).clone()
            local[slots[0],seat,:2]=exposure_xy
            update(wp.from_torch(local),detections,wp.from_torch(clock[t]),active,dt_control)
            for buf,old in zip(buffers,opponent):
                buf[rival]=old
            # The stock kernel assigns zero age to new measurements. A late
            # exposure is already one control tick old (< its 0.5 s freshness
            # threshold). Adjust only just-refreshed tracks and goal ages.
            lag=self.age*(clock[t]!=30)*wp.to_torch(active).bool()
            track_age=buffers[0][:,:,:,4]
            current=track_age[slots]
            track_age[slots]=torch.where(current==0,lag[:,None],current)
            goals=buffers[3][:,:,:2]
            heading=buffers[4][slots]
            extra=(goals[slots]==0)*lag[:,None]
            goals[slots]+=extra
            heading[:,7:9]+=extra
            # Corresponding goal VOI age terms in mini_optics_warp.
            heading[:,10]=(heading[:,10]+extra[:,1]/14.).clamp_max(3.)
            heading[:,11]=(heading[:,11]+extra[:,0]/20.).clamp_max(3.)
            buffers[4][slots]=heading
            return belief.tracks,belief.summary

        self.age=torch.zeros(n,device="cuda")
        def observe():
            nonlocal exposure_xy
            t=a._controls
            fresh=a._observed!=t
            if fresh and raw[0] is not None:
                # Restore the original camera cache before velocity estimation.
                # Never accumulate bias or latency in the acquisition buffer.
                cars[slots],det[slots]=raw
            out=obs()
            if fresh:
                c,d=cars[slots],det[slots]
                raw[:]=c.clone(),d.clone()
                c[:,:2]+=self.bias
                live=d[:,:,0]>=0
                d[:,:,:2]+=self.bias[:,None,:]*live[...,None]
                c[:,2:4]+=self.bias*(c[:,6:]>.5)
                old,old_d=prev
                prev[:]=c.clone(),d.clone()
                if old is not None and t==0:
                    raise RuntimeError("inconsistent camera origin")
                if old is not None:
                    late=self.late[t]
                    if shifted[t]:
                        # Use the dated pose for camera geometry on a delayed
                        # delivery only. A held tick still uses the live pose.
                        exposure_xy=torch.where((late & (clock[t]!=30))[:,None],old[:,:2],c[:,:2])
                    c[:,2:]=torch.where(late[:,None],old[:,2:],c[:,2:])
                    d=torch.where(late[:,None,None],old_d,d)
                self.age.copy_(torch.as_tensor((t-self.stamp[t])*.15,device="cuda"))
                cars[slots]=c
                det[slots]=d
            return out

        begin=monotonic()
        graph=wp.capture_launch
        index=0
        def advance(graph_id):
            nonlocal index
            if graph_id is not a._graph or index>=30:
                raise RuntimeError("unknown graph")
            wp.launch(gmr,n,[a._controls,index,1,self.seats,a.active,self.schedule,a.dr_delay,
                      a.dr_params,a.cmd,a._cmd_exec,mem,counts,a.foul_counts,prior],device=a.dev)
            index+=1
            graph(graph_id)

        with apply_motion(a,modes,BUDGET):
            original=a.step
            def step():
                nonlocal index
                t=a._controls
                if t%100==0:
                    wp.synchronize_device(a.dev)
                    print("tick",t,"elapsed",round(monotonic()-begin,2),check_resources(),flush=True)
                if callback:
                    callback(g,t,slots,self.age,cmd)
                index=0
                with patch.object(wp,"capture_launch",advance):
                    original()
                if index!=30:
                    raise RuntimeError("wrong simulation step count")
            with patch.object(a,"step",step),patch.object(a,"observe",observe), \
                    patch.object(belief,"update",delivered_belief):
                yield


def delivery(delays):
    from strategy_v2.mini_lane import fresh
    if not np.isfinite(delays).all() or delays.min()<0 or delays.max()>250:
        raise ValueError("unsupported camera latency")
    out=np.zeros(delays.shape,np.int32)
    # Start after the first image has arrived, then advance on the 5 Hz clock.
    prior=0
    for t in range(1,len(delays)):
        out[t]=np.where(delays[t]<=100,t,prior) if fresh(t) else prior
        if fresh(t):
            prior=t
    return out


def play(start,size,roles,domain,golden,hook=None,calibration=None):
    from strategy_v2.mini_whole import runner_type
    from strategy_v2.strategy_trials import MatchRunner, RIVALS, GOLD, DomainRandomizationConfig
    rows=layout(start,size,roles)
    n=len(rows)
    from strategy_v2.mini_optics import optics,nominal
    env=Domain(rows,domain,calibration["simulation"] if calibration else None)
    g=env.create(MatchRunner if golden else runner_type())
    a=g.arena
    with torch.no_grad(),torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        if not golden:
            # Reserve the external seat for a frozen self-play peer or
            # the project's original feint/recall opponent during training.
            from strategy_v2.feint_arena import code
            g.init(Namespace(seed=start,layouts=size,name="noise",dr=True),
                   [("read",r if r not in ("recall","self") else "br2") for r in roles],external=True)
            if set(roles)&{"recall","self"}:
                for i,(_,r,s) in enumerate(rows):
                    if r in ("recall","self"):
                        g.code[2*i+1-s]=code("read" if r=="self" else "recall")
                g.assign()
            g.start(size)
            del g.ref
            if not np.array_equal(g.sides,env.side):
                raise RuntimeError("seat mismatch")
        from contextlib import nullcontext
        extra=hook.install(g,env) if hook else nullcontext()
        modes=np.eye(2,dtype=np.int32)[env.side]*4
        modes[[r=="self" for _,r,_ in rows]]=4
        planes=calibration["planes"] if calibration else nominal()
        if not golden:
            a._lidar_mask.assign((modes==0).astype(np.int32))
        with optics(g,modes,planes),env.connect(g,hook),extra:
            if golden:
                pairs=[(GOLD["ppo"],RIVALS[{"recall":"shadow","self":"ppo"}.get(r,r)])[::1-2*s] for _,r,s in rows]
                sensors=[(False,r!="self")[::1-2*s] for _,r,s in rows]
                g._run_period(env.seeds.tolist(),pairs,golden=True,lidar_opponent=sensors,
                              dr_config=DomainRandomizationConfig(),dr_seed=384737)
            else:
                for t in range(800):
                    g.tick(t)
        if not golden:
            g.result()
        if not np.array_equal(a.seeds.numpy(),env.seeds):
            raise RuntimeError("seed mismatch")
        if hook:
            hook.finish(g,env)
        winner,score,valid,health,seconds=[v.numpy().copy() for v in
                   (a.winner,a.score,a.valid,a.health,a.event_time)]
        if not golden:
            p=a.settled_q.numpy()[:,4:].reshape(n,32,3)
            x,y=p[:,:,0],p[:,:,1]
            c,v=a._colors.numpy(),a._values.numpy()
            for s,(lo,hi) in enumerate(((.0335,.3665),(2.6335,2.9665))):
                expected=(v*(x>lo)*(x<hi)*(y>.7335)*(y<1.2665)*(c==s+1)).sum(1)
                if np.any((expected!=score[:,s])&(valid!=0)):
                    raise RuntimeError("settled score mismatch")
    return [dict(actual_seed=seed,role=role,side=s,winner=int(winner[i]),valid=int(valid[i]),
                 health=int(health[i]),own=int(score[i,s]),rival=int(score[i,1-s]),
                 seconds=round(float(seconds[i]),4) if golden else 120.)
            for i,(seed,role,s) in enumerate(rows)]


if __name__=="__main__":
    from . import TRAIN, ROLES
    setup()
    rows=play(TRAIN-20000,8,ROLES,"random",False)
    print("baseline",len(rows),sum(r["valid"] for r in rows),rows[:1])
