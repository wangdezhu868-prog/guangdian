"""Four-point pitch and height recovery from a physical height gauge. No camera input."""
import csv,json,argparse
from math import asin,cos,radians,degrees,isfinite,sin,tan
from .settings import setting,FOOT,DECK_TOP,ARM,DECK_BOTTOM

KEYS=("rear_left","rear_right","front_left","front_right")
PARAMS=("target_height","target_pitch","pupil","axis","barrel","cap")

def read_row(r):
    target=[float(r[k]) for k in PARAMS]
    z,tilt,pupil,axis,_,cap=target
    goal=setting(*target)
    heights=[float(r[k]) for k in KEYS]
    if not all(isfinite(h) and 100<h<275 for h in heights):
        raise ValueError("height measurement range")
    a,b,c,d=heights
    rear,front=(a+b)/2,(c+d)/2
    skew=(a-c)-(b-d)
    if abs(skew)>.25 or max(abs(a-b),abs(c-d))>1:
        raise ValueError("level the table and remove twist before fine adjustment")
    if not 3.<rear-front<18.:raise ValueError("check 100 mm spacing and orientation")
    t=asin((rear-front)/100.)
    p=rear-DECK_TOP*cos(t)
    x=(FOOT+pupil)*cos(t)+(DECK_TOP+axis)*sin(t)
    z_now=rear+axis*cos(t)-(FOOT+pupil)*sin(t)
    jack=(DECK_BOTTOM-cap)/cos(t)-ARM*tan(t)
    correction=(goal["tip_center_z"]-goal["pivot_z"]-jack)/.8
    return dict(phase=r["phase"],estimated_angle_deg=degrees(t),estimated_z_mm=z_now,
                estimated_eye_x_mm=x,left_minus_right_deg=degrees(asin(((a-b)+(c-d))/120)),
                twist_mm=skew,raise_upper_board_mm=goal["pivot_z"]-p,
                raise_jack_turns=correction,tilt_error_deg=degrees(t)-tilt,
                z_error_mm=z_now-z)

def report(rows):
    if not rows:raise ValueError("empty run")
    if len({r["run"] for r in rows})!=1 or not rows[0]["run"].strip():raise ValueError("mixed runs")
    if not all(r["source"]=="measured" for r in rows):raise ValueError("require measured")
    if any(len({float(r[k]) for r in rows})!=1 for k in PARAMS):raise ValueError("static setup changed")
    if any(not r["phase"].strip() for r in rows) or len({r["phase"] for r in rows})!=len(rows):
        raise ValueError("duplicate or unnamed phase")
    estimates=[read_row(r) for r in rows]
    a=estimates[0]
    for item in estimates:
        item["angle_shift_from_first_deg"]=item["estimated_angle_deg"]-a["estimated_angle_deg"]
        item["height_shift_from_first_mm"]=item["estimated_z_mm"]-a["estimated_z_mm"]
    return dict(run=rows[0]["run"],method="mechanical estimate only",rows=estimates)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("csv")
    with open(p.parse_args().csv,encoding="utf-8-sig",newline="") as f:
        print(json.dumps(report(list(csv.DictReader(f))),allow_nan=False,indent=2))
