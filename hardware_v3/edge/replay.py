"""CAD contact comparison. CPU only. Run from the project root."""
from pathlib import Path
import os
if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[var]="1"
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from hardware_v3.contact_fit import width

HERE = Path(__file__).resolve().parent
SHAPES = {
    "M294":(294,None), "L294":(294,.6), "L296":(296,.6), "M297":(297,None),
    "L297":(297,.6), "L298":(298,.6), "R297":(297,2.), "C297":(297,-1.5)
}
BANDS = {"nominal":(.45,.32), "smooth":(.32,.32), "grip":(.60,.32),
         "floor_low":(.45,.24), "floor_high":(.45,.40)}


def outline(key):
    w,r=SHAPES[key]
    h=w/2
    if r is None:
        return [(144,.15),(h,.15),(h,h-.2),(144,143.8)]
    # Only the exterior of each rigid L can contact discs. Its inner
    # diagonal closure is strictly inside the body, behind both panels.
    if r<0:
        tip=[(h,h+r),(h+r,h)]
    else:
        tip=[(h-r+r*math.cos(t),h-r+r*math.sin(t)) for t in np.linspace(0,math.pi/2,17)]
    return [(144,.15),(h,.15),*tip,(.15,h),(.15,144)]


def xml(key,cad=None):
    cad=cad or width.profile()
    w,r=SHAPES[key]
    cad={**cad,"full_width":w,"half_xy":outline(key)}
    tree=ET.fromstring(width.width_mjcf("panels294",cad))
    if r is not None:
        # Four connected L corners instead of eight mitered halves.
        asset=tree.find("asset")
        for el in list(asset):
            if int(el.attrib["name"][-1])%2==0:
                asset.remove(el)
        for car in ("red","white"):
            body=tree.find(f"./worldbody/body[@name='{car}']")
            for el in body.findall("geom"):
                if int(el.attrib["mesh"][-1])%2==0:
                    body.remove(el)
    return ET.tostring(tree,encoding="unicode")


def start(case,offset):
    if case=="single":
        return [[900,1000+offset]],[0]
    assert case in ("row","pack")
    rows=3 if case=="pack" else 1
    sign=1 if offset>=0 else -1
    return ([[900+69*r,1000+sign*(abs(offset)+71*c)] for r in range(rows) for c in range(-4,1)],
            [4+5*r for r in range(rows)])


def trials():
    for kind in ("single","row","pack"):
        for y in (142,146,148,150,151,152,153,154,155,156,157,158,159,160,162,168,180,181,182,183,-154):
            yield "nominal",kind,y
    for band in list(BANDS)[1:]:
        for y in (151,152,153,154,155,156,157):
            yield band,"pack",y


def replay(key):
    m=mj.MjModel.from_xml_string(xml(key))
    array=[]
    for band,kind,y in trials():
        mu_p,mu_f=BANDS[band]
        # Local worker process only. No changes to the original source files.
        old=width.MU
        width.MU=mu_f
        try:
            m.geom_friction[np.isin(m.geom_bodyid,[1,2]),0]=mu_p
            pose,ids=start(kind,y)
            result=width.run(m,pose)
        finally:
            width.MU=old
        move=np.array(result["delta_xy_mm"])
        assert result["residual_max_mm_s"]<.1
        assert not any(abs(v)>500 for v in move.flat)
        array.append(dict(band=band,kind=kind,outer_y=y,start_xy_mm=pose,outer_ids=ids,
                          outer_advance_200=len(set(ids)&set(result["advance200_ids"])),
                          outer_dx_mm=move[ids,0].tolist(),outer_dy_mm=move[ids,1].tolist(),**result))
    return key,array


def summarize(array):
    def subset(kind,band,lo=151,hi=159):
        return [a for a in array if a["kind"]==kind and a["band"]==band and lo<=a["outer_y"]<=hi]
    def stats(a):
        dx=np.concatenate([r["outer_dx_mm"] for r in a])
        dy=np.concatenate([r["outer_dy_mm"] for r in a])
        return dict(pieces=len(dx),dx_mean=round(float(dx.mean()),3),dy_abs_mean=round(float(np.abs(dy).mean()),3),
                    n200=sum(r["outer_advance_200"] for r in a),n_all=sum(len(r["advance200_ids"]) for r in a),
                    n50=int((dx>=50).sum()))
    short={k:stats(subset(k,"nominal")) for k in ("single","row","pack")}
    short["pack154"]={band:subset("pack",band,154,154)[0]["outer_dx_mm"] for band in BANDS}
    short["grid151_157"]={band:stats(subset("pack",band,151,157)) for band in BANDS}
    short["leak"]={str(y):subset("single","nominal",y,y)[0]["delta_xy_mm"][0] for y in (180,181,182,183)}
    return short


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,choices=(1,2),default=2)
    a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=dict(pool.map(replay,SHAPES))
    summary={k:summarize(v) for k,v in results.items()}
    record=dict(engine="MuJoCo native CPU "+mj.__version__,stock_cad=width.profile()["sha256"],
                geometry_width_and_tip=SHAPES,plate_and_floor_mu=BANDS,simulated_not_measured=True,
                rollouts=sum(map(len,results.values())),summary=summary)
    (HERE/"summary.json").write_text(json.dumps(record,indent=2)+"\n","utf8")
    (HERE/"results.jsonl").write_text("".join(json.dumps(dict(variant=k,**row))+"\n"
                                         for k,v in results.items() for row in v),"utf8")
    for k,s in summary.items():
        print(k,s["pack154"]["nominal"],s["pack"],s["leak"]["181"])


if __name__=="__main__":
    main()
