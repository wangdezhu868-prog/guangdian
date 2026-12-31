"""Batched hardware MuJoCo Warp flat-plate pushes, CPU MuJoCo and Pymunk cross-check."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


DT = .004
PUSH, BRAKE = 400,100
LANES = np.array([-.105,-.035,.035,.105])
ROOT = Path(__file__).resolve().parents[1]


def mjcf(ls_iterations):
    bodies=[]
    for i,v in enumerate(LANES):
        bodies.append(f'''<body name="disc{i}" pos=".92 {1+v} .0085">
          <joint name="dx{i}" type="slide" axis="1 0 0"/><joint name="dy{i}" type="slide" axis="0 1 0"/>
          <joint name="dz{i}" type="slide" axis="0 0 1"/><joint name="yaw{i}" type="hinge" axis="0 0 1"/>
          <geom name="d{i}" type="cylinder" size=".0335 .0085" mass=".03" friction=".30 .001 .0001"/>
        </body>''')
    return f'''<mujoco model="fixed_heading_four_discs">
      <option timestep="{DT}" gravity="0 0 -9.81" solver="Newton" iterations="32" ls_iterations="{ls_iterations}"
              integrator="Euler" cone="pyramidal"/>
      <default><geom condim="3" solref=".012 1"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="3 2 .1" contype="1" conaffinity="1" friction=".32 .001 .0001"/>
        <body name="car" pos=".5 1 .025">
          <joint name="carx" type="slide" axis="1 0 0"/><joint name="cary" type="slide" axis="0 1 0"/>
          <geom name="plate" type="box" size=".15 .15 .022" mass="1.8" friction=".45 .001 .0001"/>
        </body>
        {''.join(bodies)}
      </worldbody>
      <actuator>
        <velocity joint="carx" kv="50" forcelimited="true" forcerange="-3.24 3.24"/>
        <velocity joint="cary" kv="50" forcelimited="true" forcerange="-3.24 3.24"/>
      </actuator>
    </mujoco>'''


def init_positions(model, shifts):
    q=np.repeat(model.qpos0[None,:],len(shifts),axis=0)
    for i in range(len(LANES)):
        addr=int(model.joint(f"dy{i}").qposadr[0])
        q[:,addr]=shifts
    return q


def endpoints(model,q):
    dims=[(int(model.joint(f"dx{i}").qposadr[0]),int(model.joint(f"dy{i}").qposadr[0]))
          for i in range(len(LANES))]
    arr=np.stack([q[:,(x,y)]+np.array([.92,1.+LANES[i]]) for i,(x,y) in enumerate(dims)],axis=1)
    return arr*1000


def native_mujoco(mj,m,q):
    states=[mj.MjData(m) for _ in q]
    for data,row in zip(states,q):
        data.qpos[:]=row
    start=perf_counter()
    for data in states:
        data.ctrl[0]=.32
        mj.mj_step(m,data,nstep=PUSH)
        data.ctrl[0]=0.
        mj.mj_step(m,data,nstep=BRAKE)
    return np.stack([d.qpos.copy() for d in states]),perf_counter()-start


def gpu_mujoco(wp,mjw,m,q):
    if not wp.is_cuda_available(): raise RuntimeError("CUDA Warp GPU is unavailable")
    with wp.ScopedDevice("cuda:0"):
        start=perf_counter()
        gpu=mjw.put_model(m)
        # Preserve per-world sticky flags; avoid printf distorting timing for
        # precision-limited line searches. Any capacity overflow fails the run.
        gpu.opt.warn_overflow &= ~(mjw.OverflowType.LS_ITERATIONS | mjw.OverflowType.ITERATIONS)
        d=mjw.make_data(m,nworld=len(q),nconmax=40,njmax=256)
        ctrl=np.zeros((len(q),m.nu),np.float32)
        ctrl[:,0]=.32
        hot=wp.array(ctrl,dtype=wp.float32)
        cold=wp.zeros_like(hot)
        q0=wp.array(q.astype(np.float32),dtype=wp.float32)
        # Compile before graph capture. Recreate pristine data before timing physics.
        wp.copy(d.qpos,q0)
        mjw.step(gpu,d)
        wp.synchronize_device()
        del d
        d=mjw.make_data(m,nworld=len(q),nconmax=40,njmax=256)
        wp.copy(d.qpos,q0)
        with wp.ScopedCapture() as capture:
            mjw.step(gpu,d)
        wp.synchronize_device()
        setup=perf_counter()-start
        start=perf_counter()
        wp.copy(d.ctrl,hot)
        for _ in range(PUSH): wp.capture_launch(capture.graph)
        wp.copy(d.ctrl,cold)
        for _ in range(BRAKE): wp.capture_launch(capture.graph)
        wp.synchronize_device()
        seconds=perf_counter()-start
        # These copies are outside the throughput measurement.
        final=d.qpos.numpy().copy()
        t=d.time.numpy().copy()
        flags=d.overflow.numpy()
        flag_counts={flag.name:int(np.count_nonzero(flags & int(flag)))
                     for flag in mjw.OverflowType if int(flag) and flag!=mjw.OverflowType.ALL
                     and np.any(flags & int(flag))}
        cap_mask=~int(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)
        if np.any(flags & cap_mask):
            raise RuntimeError(f"MuJoCo Warp capacity overflow: {flag_counts}")
        if not np.allclose(t,(PUSH+BRAKE)*DT,atol=2e-4):
            raise RuntimeError(f"Unexpected final GPU time {t.min()}, {t.max()}")
        return final,seconds,setup,flag_counts


def pymunk_endpoints(shifts):
    from contact_model import Arena
    from arena import Car,Piece
    rows=[]
    start=perf_counter()
    for v in shifts:
        w=Arena()
        w.cars["red"]=Car(500,1000)
        w.pieces=[Piece(i,"red","pawn",920,(1.+lane+v)*1000) for i,lane in enumerate(LANES)]
        w.rebuild()
        w.ignore_car("white")
        w.step((320,0),(0,0),PUSH*DT)
        w.step((0,0),(0,0),BRAKE*DT)
        rows.append([[p.x,p.y] for p in w.pieces])
    return np.array(rows),perf_counter()-start


def main():
    import mujoco as mj
    import mujoco_warp as mjw
    import warp as wp
    from importlib.metadata import version
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worlds",type=int,default=32)
    ap.add_argument("--ls-iterations",type=int,default=40)
    ap.add_argument("--out",type=Path,default=ROOT/"win_lab/results/gpu_physics.json")
    args=ap.parse_args()
    if not 1<=args.worlds<=256: ap.error("Use 1–256 worlds")
    wp.init()
    xml=mjcf(args.ls_iterations)
    model=mj.MjModel.from_xml_string(xml)
    shifts=np.linspace(0.,.085,args.worlds)
    q=init_positions(model,shifts)
    gpu,gt,setup,flags=gpu_mujoco(wp,mjw,model,q)
    cpu,ct=native_mujoco(mj,model,q)
    pe,pt=pymunk_endpoints(shifts)
    ge,ce=endpoints(model,gpu),endpoints(model,cpu)
    if not np.isfinite(ge).all() or not np.isfinite(ce).all():
        raise RuntimeError("Nonfinite rigid-body endpoint")
    delta=np.linalg.norm(ge-ce,axis=-1)
    pd=np.linalg.norm(ge-pe,axis=-1)
    # Physical sanity check on centered and glancing contacts, recorded per world.
    if not (ge[0,:,0]-920>200).all(): raise RuntimeError("Centered plate failed to move its four discs")
    result=dict(
        worlds=args.worlds,steps=PUSH+BRAKE,seconds_per_world=DT*(PUSH+BRAKE),disc_count=4,
        device=wp.get_device("cuda:0").name,driver=wp.get_cuda_driver_version(),
        versions={n:version(n) for n in ("mujoco-warp","mujoco-core","warp-lang")},
        cuda_graph=True,ls_iterations=args.ls_iterations,solver_iterations=int(model.opt.iterations),
        overflow_worlds_by_flag=flags,setup_warmup_and_capture_s=round(setup,3),gpu_batch_wall_s=round(gt,5),
        native_cpu_serial_wall_s=round(ct,5),cpu_to_gpu_same_model_speed_ratio=round(ct/gt,3),
        gpu_worldsteps_per_s=round(args.worlds*(PUSH+BRAKE)/gt),pymunk_check_wall_s=round(pt,4),
        cpu_gpu_disc_endpoint_median_mm=round(float(np.median(delta)),4),
        cpu_gpu_disc_endpoint_p95_mm=round(float(np.percentile(delta,95)),4),
        cpu_gpu_disc_endpoint_max_mm=round(float(delta.max()),4),
        cpu_gpu_disc_differences_over_radius=int(np.count_nonzero(delta>33.5)),
        pymunk_gpu_disc_endpoint_median_mm=round(float(np.median(pd)),3),
        pymunk_gpu_disc_endpoint_p95_mm=round(float(np.percentile(pd,95)),3),
        pymunk_gpu_disc_endpoint_max_mm=round(float(pd.max()),3),
        scene_sha256=hashlib.sha256(xml.encode()).hexdigest(),
        comparison=[dict(lateral_offset_mm=round(float(s*1000),3),
                         gpu_mm=np.round(g,3).tolist(),native_cpu_mm=np.round(c,3).tolist(),
                         pymunk_mm=np.round(p,3).tolist())
                    for s,g,c,p in zip(shifts,ge,ce,pe)])
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k!="comparison"},indent=2))


if __name__=="__main__":
    main()
