"""CPU-only replay of project MJCF and scalar trace of the two Warp drive functions."""
import ast
from types import SimpleNamespace
from pathlib import Path
import argparse
import numpy as np
import mujoco as mj
from win_lab.gpu_physics import mjcf
from .simulation import ROOT,original_mjcf,floor_xml,rollout,write
from .fit import digest


def trace(relative,function,speed,mu,spin=15.):
    """Execute only the disk branch as scalar NumPy, not a Warp/GPU test."""
    source=ROOT/relative
    node,=[n for n in ast.walk(ast.parse(source.read_text("utf8"))) if isinstance(n,ast.FunctionDef) and n.name==function]
    node.decorator_list=[]
    for a in node.args.args:a.annotation=None
    namespace={"DT":.005,"wp":SimpleNamespace(tid=lambda:(0,2),min=min,max=max,length=np.linalg.norm,
        vec2=lambda a,b:np.array([a,b]),clamp=np.clip)}
    exec(compile(ast.Module(body=[node],type_ignores=[]),relative,"exec"),namespace)
    v=np.zeros((1,100));v[0,4]=speed;v[0,6]=spin
    f=np.zeros_like(v)
    args=[v,f,np.zeros((1,4)),np.zeros(1)]
    if function=="_drive_v2":
        args.append(np.array([[mu,.65,1.,1.,.09,1.]]))
    namespace[function](*args)
    return dict(speed_m_s=speed,force_x_n=float(f[0,4]),torque_nm=float(f[0,6]))


def cylinder_probe(floor_setting,priority=False,kg=.03):
    # Hold an isolated disk at prescribed slip speed after settling.
    xml=floor_xml(kg,floor_setting) if priority else mjcf(40)
    model=mj.MjModel.from_xml_string(xml)
    floor=model.geom("floor")
    floor.friction[0]=floor_setting
    data=mj.MjData(model)
    mj.mj_step(model,data,nstep=80)
    dof=int(model.joint("dx0").dofadr[0])
    def contacts(a,b):
        ids={model.geom(a).id,model.geom(b).id}
        return [c for c in data.contact if set(c.geom)==ids]
    floor_hit=contacts("floor","d0")[0]
    actual=float(floor_hit.friction[0]);dim=int(floor_hit.dim)
    vals=[]
    for i in range(275):
        data.qvel[dof]=.071
        mj.mj_step(model,data)
        vals.append(-data.qfrc_constraint[dof])
    data.qpos[int(model.joint("carx").qposadr[0])]=.92+data.qpos[dof]-.5-.15-.0335+.001
    mj.mj_forward(model,data)
    plate=contacts("d0","plate")
    require=bool(plate and actual>0)
    assert require
    return dict(requested_mu=floor_setting,floor_priority=int(floor.priority[0]),
                disk_priority=int(model.geom("d0").priority[0]),floor_disk_mu=actual,
                plate_disk_mu=float(plate[0].friction[0]),condim=dim,
                mean_drag_n=float(np.mean(vals[25:])),zero_drag_steps=int(np.count_nonzero(np.array(vals[25:])==0)),
                samples=250,nominal_mu_mg_n=actual*kg*9.81)


def audit():
    old="win_lab/warp_match.py";v2="strategy_v2/arena_v2.py"
    m=mj.MjModel.from_xml_string(original_mjcf())
    assert not np.any(m.opt.gravity) and m.ngeom==38 and m.geom("red_plate").size[0]==.15
    floor=[cylinder_probe(v,p) for v,p in [(.32,False),(.12,False),(.30,False),(.12,True),(.50,False)]]
    assert np.allclose([r["floor_disk_mu"] for r in floor],[.32,.30,.30,.12,.50])
    assert np.allclose([r["plate_disk_mu"] for r in floor],.45)
    assert abs(floor[1]["mean_drag_n"]-floor[2]["mean_drag_n"])<1.e-9
    assert floor[1]["mean_drag_n"]>floor[3]["mean_drag_n"]>0
    trials=[]
    for mu in (.12,.24,.32,.40):
        row=dict(mu_input=mu,win_lab=trace(old,"_drive",.32,mu),v2=trace(v2,"_drive_v2",.32,mu),
                 at_5mm_s=trace(v2,"_drive_v2",.005,mu),cpu_30g=rollout(.03,mu),cpu_45g=rollout(.045,mu))
        assert np.isclose(row["v2"]["force_x_n"],-row["cpu_30g"]["initial_drag_n"])
        assert np.isclose(row["win_lab"]["force_x_n"],-.03*.32*9.81)
        assert np.isclose(row["cpu_30g"]["distance_mm"],row["cpu_45g"]["distance_mm"])
        assert np.isclose(row["cpu_45g"]["initial_drag_n"],1.5*row["cpu_30g"]["initial_drag_n"])
        trials.append(row)
    paths=(old,v2,"win_lab/gpu_physics.py","win_lab/device_arena.py","game/match.py")
    return dict(mujoco=mj.__version__,source="CPU native + scalar source trace; no GPU or physical trials",
                hashes={k:digest(ROOT/k) for k in paths},cylinder=floor,planar=trials,
                plate_full_width_mm=2000*float(m.geom("red_plate").size[0]),gravity=m.opt.gravity.tolist(),
                planar_mass_g=1000*float(m.body("disc0").mass[0]),substep_s=m.opt.timestep)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    result=audit()
    if args.out:write(args.out,result)
    print(result["cylinder"],result["planar"][2])
