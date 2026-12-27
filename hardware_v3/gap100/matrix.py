"""Nominal centres. Mechanical coordinates +X forward, +Y left. Units mm and degrees."""
from __future__ import annotations
from pathlib import Path
from math import hypot,sin,cos,radians
import csv

ROOT=Path(__file__).resolve().parent
SIDES=("F","L","B","R")
NAMES=("front","left","rear","right")
GAPS=(0,20,35,60,85,95,99,100,101,105,115,140)
STATIONS={"C":(0,0),"P72":(72,0),"M72":(-72,0),"P120":(120,0),"M120":(-120,0),
          "P147":(147,0),"M147":(-147,0),"AP15":(147,15),"AM15":(-147,-15),
          "AP30":(147,30),"AM30":(-147,-30),"AP45":(147,45)}
HALF=147.
R=33.5
LIMIT=100.


def dist(x,y,r=R,half_x=HALF,half_y=HALF):
    return hypot(max(abs(x)-half_x,0.),max(abs(y)-half_y,0.))-r


def turn(x,y,n):
    return ((x,y),(-y,x),(-x,-y),(y,-x))[n%4]


def position(face,station,g):
    tangent,theta=STATIONS[station]
    rad=radians(theta)
    n=33.5+float(g)
    u,v=HALF+n*cos(rad),tangent+n*sin(rad)
    index=SIDES.index(face)
    x,y=turn(u,v,index)
    # Positive half on sheet A, negative half on B. A4 rim measured from lower left.
    return dict(case_id=f"{face}-{station}-{int(g):03d}",x_forward_mm=round(x,9),
          y_left_mm=round(y,9),z_mm=17,face=face,station=station,gap_mm=g,under100=int(g<LIMIT),
          normal_mm=round(u,9),tangent_left_mm=round(v,9),toe_angle_deg=theta,
          outward_axis_from_body_x_deg=(index*90+theta)%360,sheet="A" if v>=0 else "B",
          sheet_x_mm=round(u-HALF+15,9),sheet_y_mm=round((15 if v>=0 else 282)+v,9),
          camera_frame_x_mm=round(x,9),camera_frame_right_mm=round(-y,9))


def rows():
    return [position(f,s,g) for f in SIDES for s in STATIONS for g in GAPS]


def table(path,records):
    with Path(path).open("w",newline="",encoding="utf8") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__=="__main__":
    data=rows()
    table(ROOT/"cases.csv",data)
    print(len(data),"positions. Nominal exact equality is outside.")
