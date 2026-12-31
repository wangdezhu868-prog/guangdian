"""Full 2-car/32-disk GPU chess matches. MuJoCo Warp owns every rigid-body step."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from arena import Arena as Rules, Config, GOALS, RADIUS, TEAMS, in_goal
from perception import LocalObserver
from win_lab.tactics import BASELINES, TACTICS, make_controller

try:
    import warp as wp
except ImportError:
    wp=None


DT=.005
CONTROL_S=.15
DISKS=32
NQ=4+3*DISKS
NCON=192
NJ=768
OUT=Path(__file__).with_name("results")/"warp_match.json"


def field_mjcf():
    walls=[]
    for name,x,y,sx,sy in (("west",-.025,1.,.025,1.05),("east",3.025,1.,.025,1.05),
                            ("north",1.5,-.025,1.50,.025),("south",1.5,2.025,1.50,.025)):
        walls.append(f'<geom name="{name}" type="box" pos="{x} {y} .15" size="{sx} {sy} .15" friction=".30 .001 .0001"/>')
    bodies=[]
    for name in TEAMS:
        bodies.append(f'''<body name="{name}" pos="0 0 .0335">
          <joint name="{name}_x" type="slide" axis="1 0 0"/><joint name="{name}_y" type="slide" axis="0 1 0"/>
          <geom name="{name}_plate" type="box" size=".15 .15 .030" mass="1.8" friction=".45 .001 .0001"/>
        </body>''')
    # Horizontal sphere sections give exact circular contact normals for equal-z
    # disk centers and vertical plates. Pin tilt, height and the two car yaws.
    radius=.0335
    inertia_z=.5*.030*radius**2
    inertia_xy=.030*(3*radius**2+.017**2)/12
    for i in range(DISKS):
        bodies.append(f'''<body name="disc{i}" pos="0 0 .0335">
          <joint name="x{i}" type="slide" axis="1 0 0"/><joint name="y{i}" type="slide" axis="0 1 0"/>
          <joint name="yaw{i}" type="hinge" axis="0 0 1"/>
          <inertial pos="0 0 0" mass=".030" diaginertia="{inertia_xy} {inertia_xy} {inertia_z}"/>
          <geom name="d{i}" type="sphere" size=".0335" friction=".30 .001 .0001"/>
        </body>''')
    return f'''<mujoco model="four_face_chess">
      <option timestep="{DT}" gravity="0 0 0" solver="Newton" iterations="32" ls_iterations="40"
              integrator="Euler" cone="pyramidal"><flag warmstart="disable"/></option>
      <default><geom condim="3" solref=".012 1" solimp=".95 .99 .001"/></default>
      <worldbody>{''.join(walls+bodies)}</worldbody>
    </mujoco>'''


if wp is not None:
    @wp.kernel(enable_backward=False)
    def _drive(velocity:wp.array2d(dtype=wp.float32), force:wp.array2d(dtype=wp.float32),
               command:wp.array2d(dtype=wp.float32), stopped:wp.array(dtype=wp.int32)):
        w,obj=wp.tid()
        if obj<2:
            k=obj*2
            v=wp.vec2(velocity[w,k],velocity[w,k+1])
            target=wp.vec2(command[w,k],command[w,k+1])
            error=target-v
            # Isotropic force-limited controller with 35 ms velocity time constant.
            a=error*wp.min(1.0/0.035,1.8/wp.max(wp.length(error),1.e-8))
            if stopped[w]!=0:
                a=wp.vec2(0.,0.)
            force[w,k]=1.8*a[0]
            force[w,k+1]=1.8*a[1]
        else:
            k=4+(obj-2)*3
            v=wp.vec2(velocity[w,k],velocity[w,k+1])
            # Dry floor drag and uniform-disk torsional drag, capped at a
            # one-step stop to prevent small velocities from alternating signs.
            f=-v*(0.030*wp.min(1./DT,(0.32*9.81)/wp.max(wp.length(v),1.e-8)))
            spin=velocity[w,k+2]
            inertia=.5*.030*.0335*.0335
            max_torque=.32*.03*9.81*2.*.0335/3.
            force[w,k]=f[0]
            force[w,k+1]=f[1]
            force[w,k+2]=wp.clamp(-spin*inertia/DT,-max_torque,max_torque)

    @wp.kernel(enable_backward=False)
    def _pin_cars(q:wp.array2d(dtype=wp.float32), v:wp.array2d(dtype=wp.float32),
                  stop:wp.array(dtype=wp.int32), ref:wp.array2d(dtype=wp.float32)):
        w,k=wp.tid()
        if stop[w]!=0:
            q[w,k]=ref[w,k]
            v[w,k]=0.

    @wp.kernel(enable_backward=False)
    def _goals(q:wp.array2d(dtype=wp.float32),v:wp.array2d(dtype=wp.float32),
               colors:wp.array2d(dtype=wp.int32),gold:wp.array(dtype=wp.int32),
               flags:wp.array(dtype=wp.int32),ticks:wp.array(dtype=wp.int32),
               first_time:wp.array(dtype=wp.float32),first_q:wp.array2d(dtype=wp.float32),
               first_v:wp.array2d(dtype=wp.float32)):
        w=wp.tid()
        ticks[w]=ticks[w]+1
        if gold[w]==0 or flags[w]!=0:
            return
        mask=int(0)
        for i in range(32):
            k=4+i*3
            x=q[w,k]
            y=q[w,k+1]
            if y>.7335 and y<1.2665:
                if colors[w,i]==1 and x>.0335 and x<.3665:
                    mask=mask|1
                if colors[w,i]==2 and x>2.6335 and x<2.9665:
                    mask=mask|2
        if mask!=0:
            flags[w]=mask
            first_time[w]=wp.float32(ticks[w])*DT
            for k in range(100):
                first_q[w,k]=q[w,k]
                first_v[w,k]=v[w,k]

    @wp.kernel(enable_backward=False)
    def _peak_all_steps(contacts:wp.array(dtype=wp.int32),constraints:wp.array(dtype=wp.int32),
                        overflow:wp.array(dtype=wp.int32),peaks:wp.array(dtype=wp.int32)):
        i=wp.tid()
        wp.atomic_max(peaks,1,constraints[i])
        wp.atomic_or(peaks,2,overflow[i])
        if i==0:
            wp.atomic_max(peaks,0,contacts[0])


def encode(world):
    if len(world.pieces)!=DISKS:
        raise ValueError("This model requires exactly 32 floor disks")
    q=np.zeros(NQ,dtype=np.float32)
    for i,t in enumerate(TEAMS):
        q[2*i:2*i+2]=[world.cars[t].x*.001,world.cars[t].y*.001]
    for i,p in enumerate(world.pieces):
        if not p.grounded:
            raise ValueError("The planar contact model requires floor contact")
        q[4+3*i:6+3*i]=[p.x*.001,p.y*.001]
    return q


def publish(world,q,v):
    for i,t in enumerate(TEAMS):
        car=world.cars[t]
        car.x,car.y=map(float,q[2*i:2*i+2]*1000.)
        car.vx,car.vy=map(float,v[2*i:2*i+2]*1000.)
    for i,p in enumerate(world.pieces):
        p.x,p.y=map(float,q[4+3*i:6+3*i]*1000.)


class DeviceBatch:
    def __init__(self,worlds):
        import mujoco as mj
        import mujoco_warp as mjw
        if wp is None or not wp.is_cuda_available():
            raise RuntimeError("MuJoCo Warp requires CUDA. CPU fallback is disabled.")
        dev=wp.get_device("cuda:0")
        self.dev=dev
        self.n=len(worlds)
        self.m=mj.MjModel.from_xml_string(field_mjcf())
        if (self.m.nq,self.m.nv,self.m.ngeom)!=(NQ,NQ,38):
            raise RuntimeError("Unexpected model dimensions")
        self.sim=mjw.put_model(self.m)
        def data():
            return mjw.make_data(self.m,nworld=self.n,nconmax=NCON,njmax=NJ)
        self.data=data()
        q0=np.stack([encode(w) for w in worlds])
        self.q0=wp.array(q0,dtype=wp.float32,device=dev)
        colors=np.array([[1 if p.team=="red" else 2 for p in w.pieces] for w in worlds],np.int32)
        self.colors=wp.array(colors,dtype=wp.int32,device=dev)
        self.golden=wp.array(np.array([w.golden for w in worlds],np.int32),dtype=wp.int32,device=dev)
        self.stop=wp.zeros(self.n,dtype=wp.int32,device=dev)
        self.ref=wp.zeros((self.n,4),dtype=wp.float32,device=dev)
        self.cmd=wp.zeros((self.n,4),dtype=wp.float32,device=dev)
        self.flags=wp.zeros(self.n,dtype=wp.int32,device=dev)
        self.ticks=wp.zeros_like(self.flags)
        self.event_time=wp.zeros(self.n,dtype=wp.float32,device=dev)
        self.event_q=wp.zeros((self.n,NQ),dtype=wp.float32,device=dev)
        self.event_v=wp.zeros_like(self.event_q)
        self.peaks=wp.zeros(3,dtype=wp.int32,device=dev)
        def step():
            d=self.data
            wp.launch(_drive,(self.n,34),[d.qvel,d.qfrc_applied,self.cmd,self.stop],device=dev)
            mjw.step(self.sim,d)
            wp.launch(_pin_cars,(self.n,4),[d.qpos,d.qvel,self.stop,self.ref],device=dev)
            wp.launch(_goals,self.n,[d.qpos,d.qvel,self.colors,self.golden,self.flags,self.ticks,
                                      self.event_time,self.event_q,self.event_v],device=dev)
            wp.launch(_peak_all_steps,self.n,[d.nacon,d.nefc,d.overflow,self.peaks],device=dev)
        started=perf_counter()
        wp.copy(self.data.qpos,self.q0)
        step()
        wp.synchronize_device(dev)
        self.data=data()
        wp.copy(self.data.qpos,self.q0)
        self.flags.zero_()
        self.ticks.zero_()
        self.event_time.zero_()
        self.peaks.zero_()
        with wp.ScopedCapture(device=dev) as capture:
            step()
        self.graph=capture.graph
        wp.synchronize_device(dev)
        self.setup_s=perf_counter()-started
        self.tick_seconds=0.
        self.steps=0
        self.peak_constraints=0
        self.peak_contacts=0
        self.overflow_bits=0
        self.iteration_flags=int(mjw.OverflowType.ITERATIONS|mjw.OverflowType.LS_ITERATIONS)

    def advance(self,commands,nstep=round(CONTROL_S/DT)):
        arr=np.asarray(commands,dtype=np.float32).reshape(self.n,2,2)
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite controller command")
        arr*=np.minimum(1.,650./np.maximum(1.e-9,np.linalg.norm(arr,axis=-1,keepdims=True)))
        self.cmd.assign((arr.reshape(self.n,4)*.001).copy())
        start=perf_counter()
        for _ in range(nstep):
            wp.capture_launch(self.graph)
        wp.synchronize_device(self.dev)
        self.tick_seconds+=perf_counter()-start
        self.steps+=nstep
        d=self.data
        q,v=d.qpos.numpy(),d.qvel.numpy()
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise RuntimeError("Nonfinite GPU physics state")
        return q,v

    def check_capacity(self):
        nc,nj,bits=map(int,self.peaks.numpy())
        self.peak_contacts=max(self.peak_contacts,nc)
        self.peak_constraints=max(self.peak_constraints,nj)
        self.overflow_bits|=bits
        if nc>=self.n*NCON or nj>=NJ or (bits & ~self.iteration_flags):
            raise RuntimeError(f"Physics capacity exceeded: contacts={nc}, constraints={nj}, mask={bits}")


def jammed(world, commands):
    red,white=(world.cars[t] for t in TEAMS)
    close=(abs(red.x-white.x)<=world.config.car_width+2 and
           abs(red.y-white.y)<=world.config.car_height+2)
    return (close and all(math.hypot(c.vx,c.vy)<8. for c in (red,white)) and
            all(math.hypot(*cmd)>50. for cmd in commands))


def boundary_audit(world,tolerance):
    uncertain=[]
    low,high={},{}
    for team in TEAMS:
        left,top,right,bottom=GOALS[team]
        low[team]=high[team]=-world.penalties[team]
        for p in world.pieces:
            if p.team!=team or not p.grounded:
                continue
            inside=min(p.x-left-RADIUS,right-RADIUS-p.x,p.y-top-RADIUS,bottom-RADIUS-p.y)
            if abs(inside)<=tolerance:
                uncertain.append(dict(id=p.id,team=team,kind=p.kind,signed_clearance_mm=round(inside,4)))
            if inside>tolerance:
                low[team]+=p.value
            if inside> -tolerance or inside>0:
                high[team]+=p.value
    return dict(tolerance_mm=round(tolerance,4),nearby=uncertain,red_minus_white_interval=[
        low["red"]-high["white"],high["red"]-low["white"]])


def periods(jobs, golden=False):
    cfg=replace(Config(),car_width=300.,car_height=300.,dt=CONTROL_S)
    worlds=[Rules(seed=seed,mirror=bool(seed%2),config=cfg,golden=golden) for seed,_,_ in jobs]
    players=[[make_controller(t,p) for t,p in zip(TEAMS,(red,white))] for _,red,white in jobs]
    obs=[[LocalObserver(t,(seed+1)*137+i) for i,t in enumerate(TEAMS)] for seed,_,_ in jobs]
    batch=DeviceBatch(worlds)
    initial=[encode(w)[4:].reshape(DISKS,3)[:,:2].copy() for w in worlds]
    max_moved=np.zeros(len(worlds),dtype=int)
    max_outside=0.
    prefix_s=None
    completed=[False]*len(worlds)
    started=perf_counter()
    ticks=400 if golden else 800
    for tick in range(ticks):
        cmds=[]
        for i,(w,pp,oo) in enumerate(zip(worlds,players,obs)):
            cmds.append([(0.,0.),(0.,0.)] if completed[i] else
                        [p.control(o.observe(w)) for p,o in zip(pp,oo)])
        q,v=batch.advance(cmds)
        batch.check_capacity()
        flags=batch.flags.numpy() if golden else None
        dirty=False
        for i,w in enumerate(worlds):
            if completed[i]:
                continue
            w.time=min(w.limit,(tick+1)*CONTROL_S)
            if golden and flags[i]:
                publish(w,batch.event_q.numpy()[i],batch.event_v.numpy()[i])
                w.time=min(w.limit,round(float(batch.event_time.numpy()[i])/DT)*DT)
                w.golden_event=tuple(t for j,t in enumerate(TEAMS) if int(flags[i]) & (1<<j))
                completed[i]=True
                continue
            publish(w,q[i],v[i])
            board=q[i,4:].reshape(DISKS,3)[:,:2]
            clearance=np.minimum(board,[3.,2.]-board)
            max_outside=max(max_outside,float(RADIUS-1000.*clearance.min()))
            max_moved[i]=max(max_moved[i], int((np.linalg.norm(board-initial[i],axis=1)>.1).sum()))
            w._mutual_stall=w._mutual_stall+CONTROL_S if jammed(w,cmds[i]) else 0.
            if w._mutual_stall>=cfg.mutual_stall_seconds and not w.finished:
                w.reset_mutual_jam()
                q[i,:4]=encode(w)[:4]
                v[i,:4]=0.
                dirty=True
        if dirty:
            batch.data.qpos.assign(q)
            batch.data.qvel.assign(v)
        if tick==19:
            prefix_s=perf_counter()-started
            print(f"3 s match prefix in {prefix_s:.2f}s after compilation (batch={len(worlds)})",flush=True)
        if golden and all(completed):
            break
    game_steps=batch.steps
    reported_clock=batch.data.time.numpy().copy()
    if not np.allclose(reported_clock,game_steps*DT,atol=.05):
        raise RuntimeError(f"GPU clock diverged from scheduled physics ({reported_clock}, {game_steps*DT})")
    settle_s=0.
    max_disk_mm_s=None
    if not golden:
        batch.stop.fill_(1)
        batch.ref.assign(q[:,:4].copy())
        v[:,:4]=0.
        batch.data.qvel.assign(v)
        while settle_s<3.0:
            q,v=batch.advance(np.zeros((len(worlds),2,2)),5)
            settle_s+=5*DT
            dv=v[:,4:].reshape(len(worlds),DISKS,3)[:,:,:2]
            max_disk_mm_s=float(np.linalg.norm(dv,axis=-1).max())*1000
            if max_disk_mm_s<.5:
                break
        if max_disk_mm_s is None or max_disk_mm_s>=.5:
            raise RuntimeError(f"Passive board did not settle: {max_disk_mm_s} mm/s")
        for i,w in enumerate(worlds):
            publish(w,q[i],v[i])
        batch.check_capacity()
    print(f"{'OT' if golden else 'regulation'} GPU scores {[w.score() for w in worlds]}",flush=True)
    records=[]
    for i,w in enumerate(worlds):
        records.append(dict(seed=jobs[i][0],red=jobs[i][1],white=jobs[i][2],time_s=round(w.time,3),
            score=list(w.score()),golden_scorers=w.golden_event,mutual_resets=w.resets,
            boundary_audit=boundary_audit(w,max_outside),
            max_disks_moved_100mm=int(max_moved[i]),terminal_cars_mm={t:[round(w.cars[t].x,1),round(w.cars[t].y,1)] for t in TEAMS},
            terminal_disks=[dict(id=p.id,team=p.team,kind=p.kind,x_mm=p.x,y_mm=p.y,
                                 counted=bool(in_goal(p.x,p.y,p.team))) for p in w.pieces]))
    return records,dict(worlds=len(jobs),golden=golden,setup_s=round(batch.setup_s,3),
        sim_wall_s=round(perf_counter()-started,3),gpu_steps_wall_s=round(batch.tick_seconds,3),
        three_s_prefix_wall_s=None if prefix_s is None else round(prefix_s,3),
        game_steps=game_steps,passive_settle_s=round(settle_s,3),max_settled_disk_speed_mm_s=max_disk_mm_s,
        peak_contacts_across_worlds=batch.peak_contacts,peak_constraints_in_world=batch.peak_constraints,
        physics_warning_bits=batch.overflow_bits,capacity_overflow_bits=batch.overflow_bits & ~batch.iteration_flags,
        max_disk_wall_penetration_mm_at_control_boundaries=round(max_outside,3))


def run(first_seed,count,batch_layouts=2,red="poach",white="intercept"):
    if count<1 or batch_layouts<1:
        raise ValueError("layout and batch counts must be positive")
    if wp is None:
        raise RuntimeError("Install Warp in the dedicated CUDA environment")
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("CUDA is unavailable; a CPU fallback is not allowed")
    from importlib.metadata import version
    if red not in BASELINES+TACTICS or white not in BASELINES+TACTICS:
        raise ValueError("Unknown baseline or tactical policy")
    results=[]
    timing=[]
    with wp.ScopedDevice("cuda:0"):
        for first in range(first_seed,first_seed+count,batch_layouts):
            jobs=[(s,r,w) for s in range(first,min(first+batch_layouts,first_seed+count))
                  for r,w in ((red,white),(white,red))]
            regs,regtime=periods(jobs)
            draws=[i for i,r in enumerate(regs) if r["score"][0]==r["score"][1]]
            extra={}
            timing.append(dict(first_seed=first,**regtime))
            if draws:
                ot_jobs=[(jobs[i][0]+800000,jobs[i][1],jobs[i][2]) for i in draws]
                goals,ot_time=periods(ot_jobs,True)
                extra=dict(zip(draws,goals))
                timing.append(dict(first_seed=first,**ot_time))
            for i,r in enumerate(regs):
                if i in extra:
                    g=extra[i]["golden_scorers"]
                    winner=g[0] if len(g)==1 else None
                    reason="golden_goal" if winner else "inspection_masses_required"
                else:
                    winner=TEAMS[int(r["score"][1]>r["score"][0])]
                    reason="regulation"
                results.append(dict(regulation=r,overtime=extra.get(i),winner=winner,reason=reason))
    return dict(device=wp.get_device("cuda:0").name,driver=wp.get_cuda_driver_version(),
        versions={k:version(k) for k in ("warp-lang","mujoco-warp")},cuda_graph=True,backend="MuJoCo Warp",
        car_size_mm=[300,300],field_mm=[3000,2000],disks=32,diameter_mm=67,initial_layout_count=count,
        first_seed=first_seed,batch_layouts=batch_layouts,
        requested_pair=[red,white],
        control_s=CONTROL_S,physics_s=DT,scene_sha256=hashlib.sha256(field_mjcf().encode()).hexdigest(),
        assumptions=["Two 1.8 kg bodies have locked yaw and planar translation.",
                     "Each 30 g disk uses a horizontal circular collision envelope, fixed floor height and disk yaw inertia. No stacking.",
                     "Floor drag (mu=.32) and force-limited drive run in CUDA kernels. Four fixed walls and body contacts use MuJoCo constraints.",
                     "Grounded scoring and tournament layout come from the original rules engine. Cameras are noisy LocalObserver models, not detector frames.",
                     "Both commands use the same pre-step observation tick. Control and scoring run on CPU; every rigid-body/contact step runs on cuda:0.",
                     "The dual-jam referee proxy requires both commanded cars at adjacent body extents and stalled for the configured 2.5 s; resets preserve disks and net time.",
                     "Unknown inspection masses remain pending if an overtime has no unique first scorer. No measured vehicle performance or win-rate inference."],
        timing=timing,matches=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=9200)
    p.add_argument("--layouts",type=int,default=1)
    p.add_argument("--batch-layouts",type=int,default=2,help="layouts per CUDA batch, with two side-swapped games per layout")
    p.add_argument("--red",choices=BASELINES+TACTICS,default="poach")
    p.add_argument("--white",choices=BASELINES+TACTICS,default="intercept")
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    if args.layouts<1 or args.batch_layouts<1:
        p.error("Use positive layout and batch-layout counts")
    result=run(args.seed,args.layouts,args.batch_layouts,args.red,args.white)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps({k:result[k] for k in ("device","timing")},indent=2))


if __name__=="__main__":
    main()
