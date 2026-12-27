"""Shift the approach line before a push. No change to drive or original sources."""
from .replay import width,mj,xml,HERE,np,json,math
import argparse


def layout(symmetric):
    pitch=77 if symmetric else 71
    return [[900+69*i,1154-pitch*j] for i in range(3) for j in range(5)]


def simulate(key,m,symmetric,shift):
    # The original car starts at y=1000. Translate the whole active scene the
    # opposite way instead of moving the car. No wall, parked vehicle or idle
    # piece is contacted. This deliberately excludes cost of alignment itself.
    original=layout(symmetric)
    start=[[x,y-shift] for x,y in original]
    data=width.run(m,start)
    assert data["residual_max_mm_s"]<.1
    delta=np.array(data["delta_xy_mm"])
    both=delta[[0,5,10,4,9,14],0]
    return dict(model=key,layout="both" if symmetric else "one",car_shift_mm=shift,
                original_center_mm=original,near_dx_mm=both[:3].tolist(),far_dx_mm=both[3:].tolist(),
                advance200=len(data["advance200_ids"]),outside_margin_at_200_mm=[round(float(v-200),3) for v in both],
                delta_xy_mm=data["delta_xy_mm"],car_end_xy_mm=[data["car_end_mm"][0],round(data["car_end_mm"][1]+shift,3)])


def clearance(width_mm,depth_mm,yaw_deg,offset_mm=0,uncertainty_mm=0):
    """Launch box fit. Uncertainty is per edge, offsets are maximum absolute shifts."""
    if not np.isfinite([width_mm,depth_mm,yaw_deg,offset_mm,uncertainty_mm]).all() or min(width_mm,depth_mm)<=0:
        raise ValueError("invalid dimensions")
    if min(offset_mm,uncertainty_mm)<0:
        raise ValueError("allowances are non-negative")
    a=math.radians(yaw_deg)
    c,s=abs(math.cos(a)),abs(math.sin(a))
    size=max(width_mm*c+depth_mm*s,depth_mm*c+width_mm*s)
    return (300-size)/2-offset_mm-uncertainty_mm


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit",nargs=5,type=float,metavar=("WIDTH","DEPTH","YAW_DEG","MISALIGNMENT","UNCERTAINTY"))
    args=p.parse_args()
    if args.fit:
        gap=clearance(*args.fit)
        print(f"Launch clearance after allowances: {gap:.3f} mm per side")
        return
    results=[]
    for key in ("M294","L296","L297","L298"):
        m=mj.MjModel.from_xml_string(xml(key))
        for symmetric in (False,True):
            for shift in (-3,0,1,2,3,5,8):
                out=simulate(key,m,symmetric,shift)
                results.append(out)
                if key in ("M294","L297") and shift in (0,3,5):
                    print(key,symmetric,shift,out["near_dx_mm"],out["far_dx_mm"],out["advance200"])
    fits=[]
    for w in (294,296,297,298):
        for yaw in (0,.1,.2,.3,.4,.5,1):
            clear=clearance(w,w,yaw)
            fits.append(dict(width=w,yaw_deg=yaw,ideal_side_room_mm=round(clear,4),
                             remaining_after_offset_0_5_and_uncertainty_0_25_mm=round(clear-.75,4)))
    (HERE/"alignment.json").write_text(json.dumps(dict(run_count=len(results),rollouts=results,launch=fits),indent=1)+"\n","utf8")


if __name__=="__main__":main()
