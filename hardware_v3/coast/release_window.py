"""Empty central lane only. Compare conservative coasting windows, not hardware settings."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
from . import short_play as sim


def window(d_mm, margin_mm=10):
    """Robust rest inside goal under prescribed uncertainty, straight unobstructed shot."""
    if d_mm not in sim.SPEED or not 0 <= margin_mm <= 100:
        raise ValueError("outside tested window")
    near = (d_mm + 15 + 33.5 + margin_mm) * .001
    far = (d_mm - 15 + 366.5 - margin_mm) * .001
    low = math.sqrt(2*.40*9.81*near/math.cos(math.radians(4)))/.92
    high = math.sqrt(2*.24*9.81*far)/1.08
    selected = (low+min(1.60, high))/2 if low < min(1.60, high) else None
    return dict(lower=low, upper=high, nominal=selected)


def compare():
    model=sim.field()
    report=dict(assumptions="Synthetic, isolated, central, target 750 mm, setup 150 ms, early brake",
                budget=.65, calibrated=False, margin_mm=10, grid={})
    for dist in sim.SPEED:
        win=window(dist)
        item=dict(bounds=win)
        report["grid"][str(dist)]=item
        # Without a robust interval keep the ordinary plate, don't cherry pick the friction.
        if win["nominal"] is None:
            continue
        rows=[]
        for mu,off,scale,angle in product((.24,.32,.40),(-15,0,15),(.92,1.,1.08),(-4,0,4)):
            params=dict(dist_mm=dist,mu=mu,error="center",occupied=False,station="forward",
                        variation=(off,scale,angle,win["nominal"]),budget=.65,early=True)
            fixed=sim.trial(model,**params,release=False)
            release=sim.trial(model,**params,release=True)
            x,y=release["final_piece_mm"]
            margin=min(366.5-x,x-33.5,1266.5-y,y-733.5)
            rows.append(dict(mu=mu,offset_mm=off,scale=scale,deg=angle,fixed=fixed,release=release,
                             margin_mm=round(margin,2)))
        item.update(summary=sim.summarize(rows),min_margin_mm=min(r["margin_mm"] for r in rows),
                    cases=rows)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    data=compare()
    if args.out:
        with args.out.open("x",encoding="utf8") as f:
            json.dump(data,f,allow_nan=False)
            f.write("\n")
    for d,r in data["grid"].items():
        print(d,{k:v for k,v in r.items() if k!="cases"})
