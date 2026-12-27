"""Desk calculations, no serial or vision data. Run with no argument for a plan.
Pass a measured.json to check the actual assembly against the hard limits.
"""
from pathlib import Path
import math,json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
plate=HERE.parent/"mechanical"/"geometry.json"
geo=json.loads(plate.read_text("utf8")) if plate.exists() else {}
X,H=geo.get("camera_aim_xz_mm",[116.,240.])
SIDE=139.
P=math.radians(geo.get("camera_theta_deg",31.))
HALF=geo.get("outer_mm",294.)/2.
DH=H-17.
FX=960/math.tan(math.radians(51))
FY=540/math.tan(math.radians(33.5))


def project(x,y):
    """OpenCV pinhole model, ideal rectified 1920x1080. x from car center."""
    d=x-X
    z=d*math.cos(P)+DH*math.sin(P)
    return 960-FX*y/z,540+FY*(DH*math.cos(P)-d*math.sin(P))/z


def disc(x):
    u,v=project(x,0)
    a=abs(project(x,33.5)[0]-project(x,-33.5)[0])
    b=abs(project(x+33.5,0)[1]-project(x-33.5,0)[1])
    return dict(center_from_chassis_mm=x,center_uv=[round(u,1),round(v,1)],
                width_px=round(a,1),height_px=round(b,1),
                whole_visible=bool(project(x-33.5,0)[1]<=1080 and project(x+33.5,0)[1]>=0))


def report():
    z=DH/math.tan(P+math.radians(33.5))
    a=HALF+33.5
    # The straight-ahead footprint is a geometric upper bound. No occlusion
    # by boards, transient blur, lens distortion, or imperfect calibration.
    grid=np.arange(-3000.,3001.,10.)
    x,y=np.meshgrid(grid,grid)
    u,v=project(np.abs(x),y)
    visible=(np.abs(x)>=X+z)&(u>=0)&(u<=1920)&(v>=0)&(v<=1080)
    # Left and right: optical centers are 23 mm farther from the chassis
    # center than the front/back pair. Translate into the front model.
    side_u,side_v=project(np.abs(y)-SIDE+X,x)
    four=visible|((np.abs(y)>=SIDE+z)&(side_u>=0)&(side_u<=1920)&(side_v>=0)&(side_v<=1080))
    def coverage(r):
        circle=(x*x+y*y<=r*r)&((np.abs(x)>a)|(np.abs(y)>a))
        return dict(radius_mm=r,dual_center_visible_pct=round(float(100*visible[circle].mean()),1),
                    four_hypothetical_pct=round(float(100*four[circle].mean()),1))
    # Screening only, 0.85 and 10.5 V are stated scenario assumptions.
    return dict(model="ideal full-FOV pinhole at 1920x1080, not a detection benchmark",
        near_center_mm=round(X+z,1),near_whole_mm=round(X+z+33.5,1),
        side_near_center_mm=round(SIDE+z,1),side_near_whole_mm=round(SIDE+z+33.5,1),
        bumper_tangent_center_mm=a,blind_travel_from_tangent_mm=round(X+z-a,1),
        shown=[disc(t) for t in (a,260,350,600,1000,1500,2000,2800)],
        coverage=[coverage(t) for t in (500,1000,1800)],
        plan=dict(usb_source_a=5,usb_source_v=5,dc_converter_floor_v=7,
                  example_input_v=10.5,assumed_efficiency=.85,example_compute_branch_input_a=round(25/.85/10.5,2),
                  chassis_supply_and_actuator_current_verified=False),
        note="Hold commissioning until label, load, actual field, watchdog, optics and weighed assembly are checked.")


def inspect(d):
    def positive(k):
        v=d.get(k)
        if type(v) not in (int,float) or not math.isfinite(v) or v<=0:
            raise ValueError("Missing measured positive number: "+k)
        return v
    ok={k:positive(k)<=300 for k in ("max_length_mm","max_width_mm","max_height_mm")}
    ok["mass_g"]=positive("mass_g")<2500
    ok["laser_max_mw"]=positive("laser_max_mw")<=1
    low,high=positive("converter_loaded_min_v"),positive("converter_max_v")
    ok["converter"]=7<=low<=high<=24
    motor=positive("motor_branch_peak_a")
    compute=positive("compute_branch_peak_a")
    ok["current_screen"]=positive("pack_rated_continuous_a")>=motor+compute
    ok["loop_budget_p99"]=positive("latency_p99_ms")<150
    for flag in ["laser_review","power_review","stop_button_test","link_loss_test",
                 "collision_brake_test","cable_sweep","yaw_axis_signs","sensor_coverage_test"]:
        ok[flag]=d.get(flag) is True
    return dict(criteria=ok,all_screens_pass=all(ok.values()),note="Screening only; inspection by organizer remains necessary.")


if __name__=="__main__":
    data=report()
    if len(sys.argv)==1:
        (HERE/"envelope.json").write_text(json.dumps(data,indent=2),encoding="utf8")
        print(data)
    else:
        results=inspect(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")))
        print(json.dumps(results,indent=2))
        raise SystemExit(0 if results["all_screens_pass"] else 1)
