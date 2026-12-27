"""Fixed-heading geometry for four equal faces. Millimetres and clockwise degrees."""
from __future__ import annotations
import math
import numpy as np
from hardware_v3.gap100.matrix import rows

HALF=147.
RADIUS=33.5


def radial(radius,yaw_error_deg):
    return 2.*radius*np.abs(np.sin(np.deg2rad(yaw_error_deg)*.5))


def transport(angle,travel_mm=420.,tangent_mm=145.,clear_half=147.):
    """Body-normal straight path at fixed CW offset. No contact simulation."""
    if not 0<clear_half<=HALF or not 0<=travel_mm<=1800:raise ValueError("invalid travel or width")
    c=math.cos(math.radians(angle))
    s=math.sin(math.radians(angle))
    # Initial puck centre in the intended face frame, t positive to its left.
    nominal_n=HALF+RADIUS+travel_mm
    n=nominal_n*c-tangent_mm*s
    t=nominal_n*s+tangent_mm*c
    margin=clear_half-abs(t)
    side_offset=max(0.,-margin)
    if side_offset>=RADIUS:
        contact="miss"
        needed=None
    else:
        contact="flat" if margin>=0 else "corner_only"
        needed=n-HALF-math.sqrt(RADIUS**2-side_offset**2)
    return dict(yaw_cw_deg=angle,travel_mm=travel_mm,t0_mm=tangent_mm,clear_half_mm=clear_half,
                cross_track_mm=travel_mm*s,t_at_face_mm=t,flat_margin_mm=margin,
                contact_if_continued=contact,required_travel_mm=needed,
                reached_in_budget=bool(needed is not None and 0<=needed<=travel_mm+1.e-8),
                edge_normal_skew_mm=2*clear_half*s,
                endpoint_position_error_mm=float(radial(math.hypot(HALF,clear_half),angle)),
                range1m_position_error_mm=float(radial(1000.,angle)))


def shell_error(angle):
    r=[v for v in rows() if v["gap_mm"] in (99.,100.)]
    p=np.array([[v["x_forward_mm"],v["y_left_mm"]] for v in r])
    gap=np.array([v["gap_mm"] for v in r])
    a=math.radians(angle)
    c,s=math.cos(a),math.sin(a)
    est=p@np.array([[c,-s],[s,c]])
    value=np.linalg.norm(np.maximum(abs(est)-HALF,0.),axis=1)-RADIUS
    # Numeric tolerance only snaps exact synthetic constructions back onto the threshold.
    value[np.abs(value-100.)<1.e-8]=100.
    return dict(yaw_error_cw_deg=angle,max_abs_gap_error_mm=float(max(abs(value-gap))),
                n_99_read_ge100=int(((gap==99)&(value>=100)).sum()),
                n_100_read_lt100=int(((gap==100)&(value<100)).sum()),n_each=48)


def ultrasonic():
    # Symmetric parallel walls and four identical offset mounts only.
    out=[]
    for separation in (2000.,3000.):
        for angle in (-2.,-1.,-.5,0.,.5,1.,2.):
            a=math.radians(angle)
            # width = (echo1+echo2+2*n_mount)*cos(a)+2*t_mount*sin(a)
            total=(separation-160.*math.sin(a))/math.cos(a)-290.
            out.append(dict(width_mm=separation,yaw_cw_deg=angle,echo_sum_mm=total,
                         delta_from_zero_mm=total-(separation-290.),
                         local_slope_mm_per_deg=(separation*math.sin(a)-160.)/math.cos(a)**2*math.pi/180.))
    return out
