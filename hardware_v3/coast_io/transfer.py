"""CPU MuJoCo transfer checks for a *released* disc, with independent run splits.

Keeps the project MJCF and all collision parameters fixed. Never writes match
settings. Fit on unobstructed slides only, then freeze before reading held-out shots.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import numpy as np
import mujoco as mj
from hardware_v3.field.session import read,write
from hardware_v3.stop.log import check
from hardware_v3.stop.overhead import lens_hash
from win_lab.warp_match import field_mjcf,DT
from .analysis import margin

BASE=Path(__file__).resolve().parents[2]
DEFAULT=.32
DR=(.24,.4)


def contract():
    """Refuse a stale bridge if the audited arena or its coefficients change."""
    names=("win_lab/warp_match.py","strategy_v2/arena_v2.py","win_lab/device_arena.py")
    text=[(BASE/k).read_text(encoding="utf-8-sig") for k in names]
    code=["".join(s.split()) for s in text]
    for source,patterns in zip(code,[
       ("DT=.005","(0.32*9.81)/wp.max(wp.length(v),1.e-8)",),
       ("floor_mu_min:float=0.24","floor_mu_max:float=0.40","dr_params[w,0]=0.32",
        "mu=dr_params[w,0]","f=-v*(0.030*wp.min(1.0/DT,(mu*9.81)/wp.max(wp.length(v),1.0e-8)))",
        "max_torque=mu*0.03*9.81*2.0*0.0335/3.0","for_inrange(120):for_inrange(5):"),
       ("ifmax_speed<0.0005:","y>0.7335andy<1.2665","x>2.6335andx<2.9665")]):
        for term in patterns:check(term in source,"re-audit arena constant: "+term)
    check(DT==.005,"changed plant dt")
    return dict(files={name:hashlib.sha256(s.encode()).hexdigest() for name,s in zip(names,text)},
        mujoco_version=mj.__version__,mjcf_sha256=hashlib.sha256(field_mjcf().encode()).hexdigest(),
        physics_s=DT,check_settled_s=5*DT,settled_speed_mm_s=.5,
        floor_default=DEFAULT,floor_dr=list(DR),cpu=True,warp_executed=False)


class Reference:
    def __init__(self):
        self.signature=contract()
        self.m=mj.MjModel.from_xml_string(field_mjcf())
        m=self.m
        check(m.nq==m.nv==100 and m.opt.timestep==DT and
              m.opt.integrator==mj.mjtIntegrator.mjINT_EULER and
              np.allclose(m.opt.gravity,0.) and np.isclose(m.body("disc0").mass,.030) and
              np.isclose(m.geom("d0").size[0],.0335) and np.isclose(m.geom("east").friction[0],.30) and
              np.isclose(m.geom("d0").friction[0],.30) and np.allclose(m.geom("d0").solref,[.012,1.])
              and np.allclose(m.geom("d0").solimp[:3],[.95,.99,.001]),"unsupported MJCF")
        self.d=mj.MjData(m)

    def run(self,initial,mu,ratio=1.):
        check(.005<=mu<=1.,"mu grid")
        m,d=self.m,self.d
        check(.24<=ratio<=1.5,"positive contact ratio")
        # Local sensitivity only. No global defaults, car contacts or files are edited.
        for name in ("d0","d1","east"):
            m.geom(name).solref[1]=ratio
        mj.mj_resetData(m,d)
        offset=np.array([3000.-initial["wall"] if initial["wall"] else 650.,500.])
        n=len(initial["pieces"])
        pos=d.qpos[4:].reshape(32,3)
        vel=d.qvel[4:].reshape(32,3)
        frc=d.qfrc_applied[4:].reshape(32,3)
        # Unused bodies live far outside the shot corridor. Pin car 0 so its +X face
        # coincides with the measured face; do not change the 300 mm simulated box.
        for i in range(32):pos[i,:2]=[.15+.11*(i%8),1.45+.11*(i//8)]
        d.qpos[:2]=(initial["car"]+offset)/1000.
        d.qpos[2:4]=[.2,.2]
        pinned=d.qpos[:4].copy()
        for i,item in enumerate(initial["pieces"]):
            pos[i,:2]=(np.array(item["xy"])+offset)*.001
            pos[i,2]=item["yaw"]
            vel[i,:2]=np.asarray(item["v"])*.001
            vel[i,2]=item["spin"]
        def snapshot():return pos[:n,:2]*1000.-offset
        trace=[snapshot()]
        inertia=.5*.030*.0335**2
        torque=mu*.03*9.81*2*.0335/3.
        for step in range(1,601):
            # arena_v2._drive_v2: acceleration clipping, one-step stop, independent spin.
            speed=np.linalg.norm(vel[:,:2],axis=1)
            scale=np.minimum(1./DT,(mu*9.81)/np.maximum(speed,1.e-8))
            frc[:,:2]=-vel[:,:2]*(.030*scale[:,None])
            frc[:,2]=np.clip(-vel[:,2]*inertia/DT,-torque,torque)
            mj.mj_step(m,d)
            d.qpos[:4]=pinned
            d.qvel[:4]=0.
            trace.append(snapshot())
            if step%5==0 and np.max(np.linalg.norm(vel[:,:2],axis=1))<.0005:break
        else:raise ValueError("CPU candidate did not settle in 3 s")
        check(np.isfinite(trace).all() and not np.any(d.warning.number) and
              np.allclose(vel[n:],0.,atol=1.e-10),"invalid physics or parked-body contact")
        return np.array(trace)


def initialize(report):
    cfg=report["settings"]
    window=report["initial_window"]
    check(window is not None,"insufficient independent pre-impact window")
    begin,end=window
    check(end-begin==4,"initial window changed")
    tr=report["trajectory"]
    t=np.asarray(tr["sample_ns"][begin:end],np.int64)
    u=(t-t[0])*1.e-9
    check(np.all(np.diff(t)>0) and .024<u[-1]<=.080,"init timing")
    mean=float(np.mean(u))
    centered=u-mean
    objects=[]
    for obj in range(2 if cfg["mode"]=="pair" else 1):
        a=np.asarray(tr["id7" if obj else "id4"][begin:end])
        xy=a[:,:2]
        velocity=(centered@xy)/(centered@centered)
        # Measured secant gives midpoint velocity. Same sub-mm curvature
        # correction for every candidate, not based on the held-out endpoint.
        speed=float(np.linalg.norm(velocity))
        if obj==0:
            check(50.<speed<2200. and velocity[0]>0,"insufficient initial speed")
            mean_xy=xy.mean(0)+.5*(DEFAULT*9810.)*np.mean(centered**2)*velocity/speed
            spin=np.deg2rad(centered@a[:,2]/(centered@centered))
        else:
            check(max(np.linalg.norm(xy-xy.mean(0),axis=1))<=cfg["optics"]["rest_jitter_mm"],
                  "second piece already struck")
            mean_xy=xy.mean(0)
            spin=0.
            velocity=np.zeros(2)
        objects.append(dict(xy=mean_xy.tolist(),v=velocity.tolist(),yaw=float(np.deg2rad(a[:,2].mean())),
                            spin=float(spin)))
    car=np.mean(tr["id6"][begin:end],axis=0)
    check(abs(car[2])<1.5,"misaligned plate")
    return dict(origin_ns=int(t[0])+round(mean*1.e9),first_test_index=end,
                car=[float(car[0]+cfg["plane"]["plate_x_mm"]-150.),float(car[1])],
                wall=cfg["plane"]["wall_x_mm"],pieces=objects)


def outcome(report,initial,trace):
    frame=report["trajectory"]
    start=initial["first_test_index"]
    t=(np.array(frame["sample_ns"][start:],np.int64)-initial["origin_ns"])*1e-9
    check(len(t)>1 and min(t)>0,"empty test interval")
    steps=np.arange(len(trace))*DT
    result={}
    diffs=[]
    for i in range(trace.shape[1]):
        key="4" if not i else "7"
        pred=trace[:,i]
        future=np.stack([np.interp(t,steps,col) for col in pred.T],axis=1)
        observed=np.asarray(frame["id"+key][start:])[:,:2]
        err=np.linalg.norm(observed-future,axis=1)
        final=pred[-1]
        delta=final-np.asarray(report["final_centres_mm"][key])
        checks=[]
        for goal in report["goals"][key]:
            d=margin(pred,goal["front_mm"],goal["top_mm"],33.5)
            inner=np.flatnonzero(d>0)
            mismatch=None if goal["final"]=="uncertain" else bool((goal["final"]=="in")!=(d[-1]>0))
            if mismatch is not None:diffs.append(mismatch)
            checks.append(dict(front_mm=goal["front_mm"],top_mm=goal["top_mm"],
                mismatch=mismatch,simulated_final_margin_mm=float(d[-1]),
                first_in_after_initial_ms=float(inner[0]*DT*1000.) if len(inner) else None))
        result[key]=dict(endpoint_error_mm=float(np.linalg.norm(delta)),delta_xy_mm=delta.tolist(),
            p95_future_error_mm=float(np.percentile(err,95)),max_future_error_mm=float(max(err)),
            final_prediction_mm=final.tolist(),line_checks=checks)
    mode=report["settings"]["mode"]
    if report["collision"] and report["collision"]["evidence"]!="response":
        mode+="_"+report["collision"]["evidence"]
    return dict(run_id=report["run_id"],mode=mode,pieces=result,
                initial=initial,settled_relative_s=float(steps[-1]),scorable_lines=len(diffs),
                mismatched_lines=sum(diffs),uncertain_lines=sum(len(s["line_checks"]) for s in result.values())-len(diffs))


def data_id(report):
    cfg=report["settings"]
    return [cfg[k] for k in ("source","setup_id","surface")]


def check_group(reports,split):
    check(reports and len(set(r["raw_sha256"] for r in reports))==len(reports)
          and len(set(r["run_id"] for r in reports))==len(reports),"duplicate or empty shots")
    for r in reports:
        check(r["settings"]["split"]==split and data_id(r)==data_id(reports[0]) and
              r["settings"]["source"]==r["source"] and r["settings"]["run_id"]==r["run_id"]
              and r["offline_only"] is True and len(r["raw_sha256"])==64,"bad split or surface")


def fit(reports,grid=None):
    check_group(reports,"fit")
    sim=Reference()
    if grid is None:grid=np.round(np.arange(.16,.501,.01),3)
    grid=np.array(grid)
    check(len(grid)>=3 and np.all(np.diff(grid)>0),"sorted grid required")
    scores=[]
    initials=[]
    for r in reports:
        check(r["settings"]["mode"]=="free" and r["coast_fit"] and r["coast_fit"]["accepted"],
              "use quality-checked free slides only")
        initial=initialize(r)
        initials.append(initial)
        final=np.asarray(r["final_centres_mm"]["4"])
        scores.append([float(np.linalg.norm(sim.run(initial,mu)[-1,0]-final)) for mu in grid])
    check(len(reports)>=3,"at least three independent fit slides")
    vals=np.asarray(scores)
    loss=np.median(vals,axis=0)
    best=int(np.argmin(loss))
    rng=np.random.default_rng(328)
    indices=rng.integers(len(reports),size=(1000,len(reports)))
    boot=grid[np.argmin(np.median(vals[indices],axis=1),axis=1)]
    return dict(schema=1,signature=sim.signature,data_id=data_id(reports[0]),source=reports[0]["source"],
        held_out=False,auto_apply=False,train_ids=[r["run_id"] for r in reports],
        train_hashes=[r["raw_sha256"] for r in reports],initials=initials,grid=grid.tolist(),
        train_endpoint_errors_mm=vals.tolist(),median_loss_mm=loss.tolist(),selected_mu=float(grid[best]),
        per_trial_mu=grid[np.argmin(vals,axis=1)].tolist(),search_boundary=bool(best in (0,len(grid)-1)),
        outside_existing_dr=not DR[0]<=float(grid[best])<=DR[1],
        trajectory_resample_95pct=np.percentile(boot,[2.5,97.5]).tolist())


def compatible(model,reports,split):
    check_group(reports,split)
    ref=Reference()
    check(model["signature"]==ref.signature and model["data_id"]==data_id(reports[0]) and
          not model["search_boundary"],"model or surface changed, or optimum at grid edge")
    check(not set(model["train_ids"])&{r["run_id"] for r in reports} and
          not set(model["train_hashes"])&{r["raw_sha256"] for r in reports},"overlapping runs")
    return ref


def contacts(model,reports):
    ref=compatible(model,reports,"fit")
    check("contacts" not in model and len(reports)>=4 and
          all(sum(r["settings"]["mode"]==mode for r in reports)>=2 for mode in ("wall","pair")),
          "fresh floor-only model and two wall plus two pair impacts required")
    grid=np.round(np.arange(.25,1.151,.05),2)
    values=[]
    for r in reports:
        check(r["collision"] and r["collision"]["evidence"]=="response","confirmed responses only")
        init=initialize(r)
        targets=np.array([r["final_centres_mm"][key] for key in ("4","7") if key in r["final_centres_mm"]])
        values.append([float(np.max(np.linalg.norm(ref.run(init,model["selected_mu"],v)[-1]-targets,axis=1)))
                       for v in grid])
    loss=np.mean(values,axis=0)
    j=int(np.argmin(loss))
    summary=dict(grid=grid.tolist(),candidate_ratio=float(grid[j]),mean_loss_mm=loss.tolist(),
         train_worst_piece_mm=values,trial_optima=grid[np.argmin(values,axis=1)].tolist(),
         boundary=bool(j in (0,len(grid)-1)),sensitivity_only=True)
    return dict(model,contacts=summary,
             train_ids=model["train_ids"]+[r["run_id"] for r in reports],
             train_hashes=model["train_hashes"]+[r["raw_sha256"] for r in reports])


def evaluate(model,reports):
    ref=compatible(model,reports,"holdout")
    results={}
    excluded=[]
    for report in reports:
        if report["initial_window"] is None:
            excluded.append(report["run_id"])
            continue
        init=initialize(report)
        options=[("stock",DEFAULT,1.),("frozen",model["selected_mu"],1.)]
        if "contacts" in model:options.append(("contact_probe",model["selected_mu"],model["contacts"]["candidate_ratio"]))
        for key,mu,ratio in options:
            pred=ref.run(init,mu,ratio)
            results.setdefault(key,[]).append(outcome(report,init,pred))
    check(results,"no usable holdout shots")
    summaries={}
    for key,rows in results.items():
        summaries[key]={}
        for mode in sorted(set(row["mode"] for row in rows)):
            trials=[row for row in rows if row["mode"]==mode]
            if not trials:continue
            # A run is the unit of evaluation; virtual goal shifts are not independent shots.
            errors=[max(v["endpoint_error_mm"] for v in row["pieces"].values()) for row in trials]
            summaries[key][mode]=dict(n=len(trials),median_worst_piece_error_mm=float(np.median(errors)),
              max_piece_error_mm=max(errors),mismatched_lines=sum(r["mismatched_lines"] for r in trials),
              scorable_lines=sum(r["scorable_lines"] for r in trials),
              uncertain_lines=sum(r["uncertain_lines"] for r in trials))
    return dict(schema=1,source=model["source"],auto_apply=False,excluded_missing_window=excluded,
           held_out=True,model_digest=lens_hash(model),frozen_mu=model["selected_mu"],
           baseline_mu=DEFAULT,summary=summaries,shots=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","contacts","verify"))
    p.add_argument("reports",nargs="+",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    inputs=[read(f) for f in a.reports]
    check((a.model is not None)==(a.mode!="fit"),"contacts and verify require --model")
    result=fit(inputs) if a.mode=="fit" else (contacts if a.mode=="contacts" else evaluate)(read(a.model),inputs)
    write(a.out,result)
    print(result.get("summary",result.get("selected_mu")))
