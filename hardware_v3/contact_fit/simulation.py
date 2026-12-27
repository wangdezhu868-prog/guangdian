"""Native CPU references and adapters. Never imports Warp or constructs a GPU arena."""
from pathlib import Path
import ast
import argparse
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from hardware_v3.field.session import write,read
from win_lab.gpu_physics import mjcf
from .fit import require

ROOT=Path(__file__).resolve().parents[2]
MU_G=9.81
R=.0335


def original_mjcf():
    # Only the local MJCF builder is executed to avoid importing the CUDA
    # harness, its decorators or other optional dependencies in CPU jobs.
    path=ROOT/"win_lab"/"warp_match.py"
    tree=ast.parse(path.read_text("utf8"))
    keep=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=="field_mjcf")
          or (isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
              and n.targets[0].id in {"DT","DISKS"})]
    env={"TEAMS":("red","white")}
    exec(compile(ast.Module(body=keep,type_ignores=[]),str(path),"exec"),env)
    return env["field_mjcf"]()


def planar_xml(kg):
    """Change all 32 disk inertials, preserving narrow-phase collision shapes."""
    require(np.isfinite(kg) and kg>0,"invalid measured mass")
    root=ET.fromstring(original_mjcf())
    ix=kg*(3*R**2+.017**2)/12
    iz=.5*kg*R**2
    for i in range(32):
        body=root.find(f"./worldbody/body[@name='disc{i}']/inertial")
        body.set("mass",str(kg))
        body.set("diaginertia",f"{ix} {ix} {iz}")
    return ET.tostring(root,encoding="unicode")


def apply_floor(model,data,mu):
    """Apply per-piece planar force in Newtons. Call before each mj_step.
    Like the project kernel, this writes the 96 disk DOFs, never the cars.
    External drive/control forces on the first four DOFs belong to the caller.
    """
    require(model.nv==100 and model.ngeom==38 and not np.any(model.opt.gravity),"expected planar field")
    require(np.isfinite(mu) and mu>=0,"bad coefficient")
    kg=model.body_mass[3:]
    require(kg.shape==(32,) and model.body(3).name=="disc0","unexpected body order")
    v=data.qvel[4:].reshape(32,3)
    f=data.qfrc_applied[4:].reshape(32,3)
    dt=model.opt.timestep
    speed=np.linalg.norm(v[:,:2],axis=1)
    f[:,:2]=-v[:,:2]*(kg*np.minimum(1/dt,mu*MU_G/np.maximum(speed,1.e-8)))[:,None]
    limit=mu*kg*MU_G*2*R/3
    f[:,2]=np.clip(-v[:,2]*(.5*kg*R**2)/dt,-limit,limit)


def floor_xml(kg,mu):
    """Local 3D benchmark. Floor alone takes priority in floor contacts."""
    require(kg>0 and mu>=0 and np.isfinite([kg,mu]).all(),"invalid calibration")
    root=ET.fromstring(mjcf(40))
    floor=root.find("./worldbody/geom[@name='floor']")
    floor.set("priority","1")
    floor.set("friction",f"{mu} .001 .0001")
    for i in range(4):
        root.find(f"./worldbody/body/geom[@name='d{i}']").set("mass",str(kg))
    return ET.tostring(root,encoding="unicode")


def measured(report):
    require(report.get("source")=="pi" and "measured" in report and "synthetic_check_only" not in report,
            "measured hand_sled report required; never deploy synthetic parameters")
    x=report["measured"]
    lo,hi=x["mu_envelope"]
    require(0<lo<=x["mu_k"]<=hi and 0<x["mass_error_kg"]<x["mass_kg"] and
            np.isfinite([lo,hi,x["mass_kg"]]).all(),"invalid fit")
    return x


def arena_kwargs(report,sweep=False):
    """Supply to the existing DomainRandomizationConfig without silently
    randomizing latency, tire traction, detector noise or drive strength."""
    x=measured(report)
    lo,hi=x["mu_envelope"] if sweep else [x["mu_k"]]*2
    return dict(floor_mu_min=lo,floor_mu_max=hi,max_speed_min=.65,max_speed_max=.65,
            lateral_scale_min=1.,lateral_scale_max=1.,drive_scale_min=1.,drive_scale_max=1.,
            cam_drop_min=.09,cam_drop_max=.09,noise_scale_min=1.,noise_scale_max=1.,delay_prob=0.)


def overrides(report):
    x=measured(report)
    return dict(estimated_kg=x["mass_kg"],estimated_mu=x["mu_k"],
                planar_cpu_body_mass_kg=x["mass_kg"],original_arena_mass_kg=.030,
                arena_v2_acceleration_only=arena_kwargs(report),
                arena_v2_sensitivity_only=arena_kwargs(report,True),
                nominal_30g_sim_force_n=.030*x["mu_k"]*MU_G,
                measured_force_n=x["net_n"],
                note="Original ArenaV2 retains 30 g. Only free deceleration is matched.")


def rollout(kg,mu,start=.32):
    """Free coast of one disk within the original planar 2-car 32-piece model."""
    m=mj.MjModel.from_xml_string(planar_xml(kg))
    d=mj.MjData(m)
    d.qpos[:4]=[.2,1.8,2.8,.2]
    q=d.qpos[4:].reshape(32,3)
    for i in range(32):q[i,:2]=(.45+.28*(i%8),.5+.34*(i//8))
    q[0,:2]=(.45,.2)
    x=q[0,0]; d.qvel[4]=start
    apply_floor(m,d,mu)
    f=-d.qfrc_applied[4]
    n=0
    while d.qvel[4]>1.e-8 and n<1000:
        apply_floor(m,d,mu)
        mj.mj_step(m,d)
        if d.ncon:break
        n+=1
    return dict(initial_drag_n=float(f),mass_kg=float(m.body("disc0").mass[0]),
                distance_mm=float(1000*(q[0,0]-x)),time_s=float(d.time),dt_s=float(m.opt.timestep),
                interrupted=bool(d.ncon or d.qvel[4]>1.e-8),final_speed_m_s=float(d.qvel[4]))


def export(report,dst):
    x=measured(report)
    kg=x["mass_kg"];mu=x["mu_k"]
    doc=overrides(report)
    doc["coast"]=rollout(kg,mu,start=float(np.mean(x["speeds_m_s"])))
    texts=dict(planar=planar_xml(kg),cylinder=floor_xml(kg,mu))
    for xml in texts.values():mj.MjModel.from_xml_string(xml)
    dst=Path(dst);dst.mkdir(exist_ok=False,parents=True)
    for key,text in texts.items():(dst/(key+".xml")).write_text(text,"utf8")
    write(dst/"parameters.json",doc)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    export(read(args.fit),args.out)
