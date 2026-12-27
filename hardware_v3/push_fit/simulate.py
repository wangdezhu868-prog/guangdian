"""Replay the observed hand carriage path using the M294 contact geometry. CPU only."""
from functools import lru_cache
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from .track import check

GRID=(.30,.34,.39,.45,.52,.60,.72)

@lru_cache(maxsize=1)
def original():
    from hardware_v3.contact_fit.width import width_mjcf
    return width_mjcf("panels294")

@lru_cache(maxsize=4)
def model(mass_g,radius_mm,n,tip):
    tree=ET.fromstring(original())
    world=tree.find("worldbody")
    for part in list(world):
        if part.get("name") not in ("red","disc0"):world.remove(part)
    car=world.find("body[@name='red']")
    # Retain the two front and two adjoining halves, as on the hand cradle.
    for part in list(car.findall("geom")):
        if part.get("mesh") not in ("panel0","panel1","panel2","panel7"):car.remove(part)
    for v in tree.find("asset"):
        xyz=np.fromstring(v.get("vertex"),sep=" ").reshape(-1,3)
        for j in (0,1):
            a=xyz[:,j];front=np.isclose(abs(a),.147);edge=np.isclose(abs(a),.1468)
            a[front]=np.sign(a[front])*n/1000
            a[edge]=np.sign(a[edge])*tip/1000
        v.set("vertex"," ".join(str(float(t)) for t in xyz.flatten()))
    ET.SubElement(car,"joint",name="fixture_yaw",type="hinge",axis="0 0 1")
    d=world.find("body[@name='disc0']")
    m=mass_g/1000.;r=radius_mm/1000.;ix=m*(3*r*r+.017**2)/12
    d.find("inertial").set("mass",str(m))
    d.find("inertial").set("diaginertia",f"{ix} {ix} {.5*m*r*r}")
    d.find("geom").set("size",str(r))
    sim=mj.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))
    check(sim.nv==6 and sim.ngeom==5 and sim.joint("x0").id==3 and sim.opt.timestep==.005 and
          not sim.opt.gravity.any() and abs(sim.geom("d0").friction[0]-.30)<1e-7,"model changed")
    return sim

def replay(c,t,car,p0,contact,floor):
    check(.30<=contact<=1. and 0.<floor<1.,"contact/floor coefficients")
    m=model(*[c[k] for k in ("mass_g","radius_mm","plate_n_mm","tip_mm")])
    # Model instance is a single-thread cache. Only panel coefficients vary.
    m.geom_friction[m.geom_bodyid==1,0]=contact
    d=mj.MjData(m)
    dt=m.opt.timestep
    steps=np.arange(int(np.ceil(t[-1]/dt))+1)*dt
    u=np.stack([np.interp(steps,t,car[:,i]) for i in range(3)],axis=1)
    u[:,:2]*=.001
    v=np.diff(u,axis=0)/dt
    y=np.empty_like(u)
    y[0]=p0
    d.qpos[3:]=p0*np.array([.001,.001,1.])
    d.qpos[:3]=u[0]
    mj.mj_forward(m,d)
    check(not d.ncon,"initial simulated intersection")
    mass=m.body_mass[2];radius=c["radius_mm"]*.001
    g=9.81*floor
    lim=mass*g*2*radius/3.
    contacts=0
    for i in range(len(v)):
        d.qpos[:3]=u[i]
        d.qvel[:3]=v[i]
        vx,vy,w=d.qvel[3:]
        f=-mass*min(1./dt,g/max((vx*vx+vy*vy)**.5,1.e-8))
        d.qfrc_applied[3:]=[f*vx,f*vy,min(lim,max(-lim,-w*.5*mass*radius**2/dt))]
        mj.mj_step(m,d)
        if d.ncon:
            if not contacts:check(abs(d.contact[0].friction[0]-contact)<1e-5,"contact mismatch")
            contacts+=1
        y[i+1]=d.qpos[3:]
    check(np.isfinite(y).all() and max(x.number for x in d.warning)==0,"physics failure")
    y[1:,:2]*=1000.
    return np.stack([np.interp(t,steps,y[:,j]) for j in range(3)],axis=1),contacts

def scores(c,t,body,disc,floor,mu):
    p0=np.median(disc[t<.35],axis=0)
    est,hits=replay(c,t,body,p0,mu,floor)
    residual=np.linalg.norm(disc[:,:2]-est[:,:2],axis=1)
    motion=(body[:,0]-body[0,0]>40)&(body[:,0]<body[-1,0]-5)
    check(motion.sum()>=10,"short observation")
    # One score per physical pass. Stationary frames cannot dominate a moving fit.
    path=float(residual[motion].mean())
    tail=float(np.linalg.norm(np.median(disc[t>t[-1]-.35,:2]-est[t>t[-1]-.35,:2],axis=0)))
    return (.7*path+.3*tail,path,tail,hits)
