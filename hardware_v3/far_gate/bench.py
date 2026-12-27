"""Generate matte test patterns and run a separate, measured, far-plane check."""
import argparse
import csv
import json
import numpy as np
from .optics import HERE, CAMERAS, project, require

def cards():
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
         '<rect width="210" height="297" fill="white"/>',
         '<g font-family="Arial,sans-serif" fill="#17283b" font-size="3.8">',
         '<text x="15" y="14" font-size="6" font-weight="bold">FAR GATE    /    67 mm</text>',
         '<text x="15" y="21">Print actual size. Matte. Top edge points away from the camera.</text>']
    for index,(x,y) in enumerate([(56,63),(151,63),(56,146),(151,146),(56,229),(151,229)]):
        upright=index%2
        cut=('<rect x="-33" y="-33" width="66" height="66"/>' if upright
             else '<circle r="33"/>')
        label=("F02 vertical" if upright else "F01 horizontal")+"    /    "+["center","6 mm","3 mm"][index//2]
        svg+= [f'<g transform="translate({x} {y})">',
               f'<g fill="none" stroke="#888" stroke-width=".15">{cut}</g>',
               '<circle r="29" stroke="black" stroke-width="2" fill="none"/>',
               f'<text y="39" text-anchor="middle">{label}</text>']
        if index<2:
            svg+=['<path fill="black" d="M-25 -2 h50 v4 h-50 Z M-2 -25 h4 v50 h-4 Z"/>',
                  '<circle r="8" fill="black"/><circle r="4" fill="white"/>']
        else:
            w=6 if index<4 else 3
            for i in range(-18,18,2*w):
                svg+= [f'<rect x="-18" y="{i}" width="16" height="{w}" fill="black"/>',
                       f'<rect x="{2+(i+18)/2}" y="-18" width="{w/2}" height="36" fill="black"/>']
        svg.append('</g>')
    svg+=['<path fill="none" stroke="#17283b" stroke-width=".25" d="M15 281h100m-100 -2v4m100-4v4M196 30v100m-2-100h4m-4 100h4"/>',
          '<text x="65" y="278" text-anchor="middle">100 mm</text>',
          '<text transform="translate(200,80) rotate(90)" text-anchor="middle">100 mm</text>',
          '<text x="127" y="282" font-size="3.3">Cut on thin grey outline</text>',
          '</g></svg>']
    (HERE/"targets_A4.svg").write_text("\n".join(svg),"utf8")

def plan():
    # All dimensions on the z=17 plane, from the optical foot. No vehicle pose input.
    fit=[(2070,320),(2070,-320),(2740,-320),(2740,320)]
    check=[(x,y) for x in (2110,2400,2690) for y in (250,0,-250)]
    return [dict(source="",run="",profile="",image="",id=f"{phase}-{j+1:02d}",x_mm=x,
                 y_left_mm=y,z_mm=17,u="",v="",top_span_px="")
            for phase,points in (("fit",fit),("check",check)) for j,(x,y) in enumerate(points)]

def template():
    data=plan()
    with (HERE/"positions.csv").open("w",newline="",encoding="utf8") as f:
        t=csv.DictWriter(f,fieldnames=list(data[0]));t.writeheader();t.writerows(data)
    with (HERE/"score_blank.csv").open("w",newline="",encoding="utf8") as f:
        t=csv.writer(f)
        t.writerow(["source","run","profile","image","layout","obstruction","true_points","reported_ge4"])

def check(rows):
    import cv2
    ledgers=plan()
    require([r["id"] for r in rows]==[r["id"] for r in ledgers],"missing, reordered or extra spot")
    for k in ("run","profile","source"):
        require(len({r[k] for r in rows})==1 and rows[0][k].strip(),"inconsistent "+k)
    name=rows[0]["profile"]
    require(name in CAMERAS and rows[0]["source"] in ("measured","synthetic"),"profile/source")
    require(all(r["image"].strip() for r in rows),"image reference required")
    a=np.array([[float(r[k]) for k in ("x_mm","y_left_mm","z_mm","u","v","top_span_px")] for r in rows])
    w,h=CAMERAS[name][:2]
    require(np.isfinite(a).all() and np.all(abs(a[:,2]-17)<=.25)
            and np.all((a[:,3:]>=0)&(a[:,3:]<[w,h,h])) and np.all(a[:,5]>0),"invalid measurement")
    # Record actual station coordinates, not arbitrary labels or hidden projections.
    require(np.max(abs(a[:,:2]-np.array([[r["x_mm"],r["y_left_mm"]] for r in ledgers])))<20,
            "spot must lie near scheduled point")
    uv=np.ascontiguousarray(a[:,3:5])
    require(cv2.isContourConvex(uv[:4].astype('float32')) and
            np.mean(uv[:2,1])>np.mean(uv[2:4,1]) and uv[0,0]<uv[1,0],"check orientation")
    H,_=cv2.findHomography(uv[:4],np.ascontiguousarray(a[:4,:2]),method=0)
    require(H is not None and np.isfinite(H).all(),"singular fit")
    for p in uv[4:]:
        require(cv2.pointPolygonTest(uv[:4].astype("float32"),tuple(map(float,p)),False)>=0,
                "outside four fitted anchors")
    back=cv2.perspectiveTransform(uv[4:,None,:],H)[:,0]
    diff=back-a[4:,:2]
    norm=np.linalg.norm(diff,axis=1)
    return dict(source=rows[0]["source"],profile=name,run=rows[0]["run"],fit=4,holdout=9,
                p50_error_mm=float(np.median(norm)),max_error_mm=float(norm.max()),
                max_depth_error_mm=float(abs(diff[:,0]).max()),max_lateral_error_mm=float(abs(diff[:,1]).max()),
                check_span_median_px=float(np.median(a[4:,5])),
                offsets_mm={r["id"]:v.tolist() for r,v in zip(rows[4:],diff)})

def tally(rows):
    require(bool(rows),"no scored trials")
    for k in ("run","profile","source"):
        require(len({r[k] for r in rows})==1 and rows[0][k].strip(),"inconsistent "+k)
    require(rows[0]["source"] in ("measured","synthetic") and rows[0]["profile"] in CAMERAS,"source/profile")
    require(all(r["image"].strip() and r["layout"].strip() and r["obstruction"].strip() for r in rows),
            "missing evidence")
    require(len({r["layout"] for r in rows})==len(rows),"one decision per independent scene")
    result={}
    for r in rows:
        pred=r["reported_ge4"].strip()
        require(pred in ("0","1","unknown") and int(r["true_points"])>=0,"label")
        positive=int(r["true_points"])>=4
        for name in ("total","condition_"+r["obstruction"]):
            t=result.setdefault(name,dict(positive=0,negative=0,tp=0,fp=0,miss=0,tn=0,unknown_pos=0,unknown_neg=0))
            t["positive" if positive else "negative"]+=1
            if pred=="unknown": t["unknown_pos" if positive else "unknown_neg"]+=1
            elif positive:t["tp" if pred=="1" else "miss"]+=1
            else:t["fp" if pred=="1" else "tn"]+=1
    for t in result.values():
        t["recall_including_unknown"]=t["tp"]/t["positive"] if t["positive"] else None
        t["fp_per_negative"]=t["fp"]/t["negative"] if t["negative"] else None
    return dict(source=rows[0]["source"],run=rows[0]["run"],profile=rows[0]["profile"],counts=result)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make",action="store_true");g.add_argument("--points");g.add_argument("--score")
    a=p.parse_args()
    if a.make:cards();template()
    else:
        with open(a.points or a.score,encoding="utf-8-sig",newline="") as f:
            print(json.dumps((check if a.points else tally)(list(csv.DictReader(f))),indent=2,allow_nan=False))
