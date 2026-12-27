"""Bench geometry in mm, +X toward the gate, +Y left, Z=0 at the supporting mat."""
from math import radians,sin,cos,tan,pi,isfinite
import argparse
import json

ARM=108.
PIVOT=56.
FOOT=32.
DECK_TOP=16.
DECK_BOTTOM=10.
CAMERA=32.97
PUPIL=35.    # provisional entrance pupil ahead of foot, replace by measured value
JACK_R=4.0  # provisional terminal radius of acorn nut
SADDLE=83.
V_BOTTOM=DECK_TOP+CAMERA-(19.5+1.)/cos(radians(30))
RODS=[(x,y) for x in (-29,139) for y in (-74,74)]
TOWER=[(x,y) for x in (-5,58) for y in (-53,53)]
JACK=[(ARM,y) for y in (-12,12)]


def setting(height=240.,pitch=6.,pupil=PUPIL,axis=CAMERA,barrel=39.,cap=JACK_R):
    """Mechanical initial adjustment. Final alignment must be measured optically."""
    if not all(isfinite(x) for x in (height,pitch,pupil,axis,barrel,cap)):raise ValueError("finite inputs")
    if not 225<=height<=270 or not 3<=pitch<=9:raise ValueError("target or inclination outside range")
    if not (0<=pupil<=65 and 30<=axis<=36 and 32<=barrel<=40 and 3<=cap<=5):
        raise ValueError("outside reference family")
    t=radians(pitch)
    z=DECK_TOP+axis
    x=FOOT+pupil
    p=height+x*sin(t)-z*cos(t)
    upper=p-38
    if upper+10>221:raise ValueError("rod too short")
    tip=p+(DECK_BOTTOM-cap)/cos(t)-ARM*tan(t)
    slope=((DECK_BOTTOM-cap)*sin(t)-ARM)/(cos(t)**2)*pi/180
    g=(z-V_BOTTOM)*cos(radians(30))-barrel/2
    if g<0:raise ValueError("saddle too high for this tube")
    return dict(target_z=height,angle_down_deg=pitch,entrance_ahead_of_socket=pupil,
                pivot_z=p,upper_board_z=upper,upper_board_bottom_z=upper-12,
                eye_x_from_pivot=x*cos(t)+z*sin(t),axis_intercept_top_mm=(height-17)/tan(t),
                tip_center_z=tip,tip_top_above_board=tip+cap-upper,
                jack_delta_mm_per_deg=slope,degrees_per_turn=.8/abs(slope),
                step_30deg_knob=.8/abs(slope)/12,
                rod_turns_for_1mm=1/1.25,pad_normal_gap_mm=g)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key,default in (("height",240),("pitch",6),("pupil",PUPIL),("axis",CAMERA),
                        ("barrel",39),("cap",JACK_R)):
        p.add_argument("--"+key,type=float,default=default)
    print(json.dumps(setting(**vars(p.parse_args())),indent=2))
