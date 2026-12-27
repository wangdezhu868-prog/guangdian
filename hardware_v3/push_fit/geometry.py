"""Mini M294 bench fixture dimensions, millimetres."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
X=(-180,130)
Y=(-130,130)
STATIONS=[("P01",0),("P01",3),("P02",0),("P02",1),("P02",3)]
ORIENTATION=[("01_flank_A",0),("02_flank_B",0),("02_flank_B",1),("01_flank_A",3)]
TAGS={6:(-74,72),7:(-74,-72)}
SLOPES={"P03Z":0.,"P03P":.05,"P03M":-.05}
STROKE=400.
GAP=40.
CENTRE=147.
TIP=146.8
R=33.5
MID=-99
RAIL=171
BASE=[(108,119),(119,108)]
MIDDLE=[(105,-8),(105,8)]
def turn(x,y,k):
    for _ in range(k):x,y=-y,x
    return x,y
def holes():
    for key,k in STATIONS:
        for a,b in (BASE if key=="P01" else MIDDLE):
            yield key+"_"+str(k),*turn(a,b,k)
    for side in (1,-1):
        for x in (-154,-44):
            yield "guide_"+("L" if side>0 else "R"),x,119*side
def matrix():
    # Declared layout before recording. Hold-out cases never enter parameter selection.
    for slope in SLOPES:
        for sign in [1,-1]:
            for y,split in [(72,"fit"),(132,"holdout"),(145,"fit"),(150,"holdout"),(154,"fit"),(158,"holdout")]:
                case=f"{slope[-1]}{'L' if sign>0 else 'R'}{y:03d}"
                offset=sign*y+GAP*SLOPES[slope]
                yield dict(case_id=case,guide=slope,split=split,edge="L" if sign>0 else "R",
                           target_t_mm=sign*y,place_x_mm=350+CENTRE+R+GAP,place_y_mm=500-offset,
                           end_x_mm=350+STROKE,end_y_mm=500-STROKE*SLOPES[slope],repeats=3)
CASES={r["case_id"]:r for r in matrix()}
