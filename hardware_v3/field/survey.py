"""17 mm plane surveys for stock, N45 or D54 near-field fixtures."""
from pathlib import Path
import argparse
import csv
import cv2
import numpy as np
from vision.detect import Calibration
from hardware_v3.electronics.calibrate_rig import POINTS
from hardware_v3.near import calibrate_d54 as d54
from .session import read,write,load_image
from .calibrate import lens_spec

NEAR=((175,100),(175,-100),(950,-780),(950,780),(180.5,70),(180.5,0),(180.5,-70),
      (230,130),(230,-130),(410,280),(410,-280),(740,550),(740,-550),(840,0))
COLUMNS=("camera","marker","usage","x_forward_mm","y_left_mm","z_mm","u_undist","v_undist",
         "mount","image")


def layout(cam,mount):
    if cam=="near" and mount=="D54":
        return np.asarray(d54.FIT+d54.CHECK,float)
    if cam not in ("front","rear") or mount not in ("stock","N45"):
        raise ValueError("use near:D54 or front/rear with stock/N45")
    sign={"front":1,"rear":-1}[cam]
    pts={"N45":NEAR,"stock":POINTS}[mount]
    return np.asarray(pts,float)*sign


def template(path,mounts):
    if not mounts: raise ValueError("no cameras")
    layouts={k:layout(k,m) for k,m in mounts.items()}
    if "near" in mounts and "front" in mounts and mounts["front"]!="stock":
        raise ValueError("D54 primary must be front:stock")
    with path.open("x",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(COLUMNS)
        for k,m in mounts.items():
            for j,(x,y) in enumerate(layouts[k]):
                writer.writerow([k,j,"fit" if j<4 else "check",x,y,17,"","",m,""])


def fit(rows,index,model):
    cam=index["camera"]
    if not rows or any(row["camera"]!=cam or row["mount"]!=rows[0]["mount"] for row in rows):
        raise ValueError("camera or mount")
    if (model["reject"] or model["camera"]!=cam or model["profile"]!=index["profile"]
            or model["source"]!=index["source"] or model["rectified_K"]!=index["rectified_K"]):
        raise ValueError("wrong lens model")
    if "lens_spec" in index and index["lens_spec"]!=lens_spec(model):
        raise ValueError("changed lens parameters")
    mount=rows[0]["mount"]
    points=layout(cam,mount)
    if len(rows)!=len(points): raise ValueError("incomplete target list")
    names={e["image"] for e in index["frames"]}
    if any(e.get("camera",cam)!=cam for e in index["frames"]):
        raise ValueError("wrong rectified image source")
    size=index["profile"]["size"]
    pixels=[]
    for i,(r,xy) in enumerate(zip(rows,points)):
        if (int(r["marker"])!=i or float(r["z_mm"])!=17 or r["image"] not in names
            or (float(r["x_forward_mm"]),float(r["y_left_mm"]))!=tuple(xy)
            or r["usage"]!=("fit" if i<4 else "check")):
            raise ValueError(f"layout or file mismatch at {cam}:{i}")
        pixels.append([float(r["u_undist"]),float(r["v_undist"])])
    uv=np.array(pixels,dtype=np.float32)
    if not np.isfinite(uv).all() or np.any(uv<0) or np.any(uv>=size):
        raise ValueError("invalid pixel")
    points[:,1]*=-1 # from mechanical left to vision right
    cfg=dict(frame="robot",camera=cam,image_points=uv[:4].tolist(),plane_points_mm=points[:4].tolist(),
        plane_z_mm=17.,pixels_per_mm=1.,image_size_px=size,mount=mount,
        source=model["source"],optics=model["profile"]["optics"],
        profile=model["profile"],rectified_K=model["rectified_K"])
    if mount=="D54":
        # Use the exact same geometry and residual gate as the standalone bench.
        config,_=d54.fit(uv,size)
        cfg.update(config)
    if "lens_spec" in index: cfg["lens_spec"]=index["lens_spec"]
    cal=Calibration(cfg)
    mapped=cv2.perspectiveTransform(uv.reshape(-1,1,2),cal.transform).reshape(-1,2)/cal.scale+cal.minimum
    error=np.linalg.norm(mapped[4:]-points[4:],axis=1)
    if not np.isfinite(error).all() or np.max(error)>10.:
        raise ValueError(f"{cam}: held-out errors mm {error.round(2)}")
    return cfg,dict(images=[r["image"] for r in rows],errors_mm=error.tolist(),max_mm=float(error.max()))


def click(im,title):
    # OpenCV desktop only. Click or nudge with WASD, Enter to accept.
    pt=[]
    def callback(event,x,y,*_):
        if event==cv2.EVENT_LBUTTONDOWN: pt[:]=[x,y]
    cv2.namedWindow(title,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title,1100,round(1100*im.shape[0]/im.shape[1]))
    cv2.setMouseCallback(title,callback)
    try:
        while True:
            preview=im.copy()
            if pt: cv2.drawMarker(preview,tuple(pt),(0,0,255),cv2.MARKER_CROSS,22,1)
            cv2.imshow(title,preview)
            key=cv2.waitKey(30)&255
            if key==27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: raise KeyboardInterrupt
            if pt and key in (10,13): return pt
            if pt:
                pt[0]+=int(key==100)-int(key==97)
                pt[1]+=int(key==115)-int(key==119)
    finally:
        cv2.destroyWindow(title)


def annotate(rows,source,out):
    if not rows: raise ValueError("empty CSV")
    keys=("u_undist","v_undist") if "u_undist" in rows[0] else ("observed_u","observed_v")
    for i,r in enumerate(rows):
        if r[keys[0]] and r[keys[1]]: continue
        folder=source/r["camera"]
        idx=read(folder/"index.json")
        if r["image"] not in {x["image"] for x in idx["frames"]}: raise ValueError("choose image first")
        im=load_image(folder/r["image"],idx["profile"]["size"])
        x=r.get("x_forward_mm",r.get("near_x_mm"))
        y=r.get("y_left_mm",r.get("near_y_mm"))
        print(i,r["camera"],x,y,r["image"],flush=True)
        r[keys[0]],r[keys[1]]=click(im,f'{i} {r["camera"]} / x {x} y_left {y}')
    with out.open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["template","click","fit"])
    p.add_argument("csv",type=Path)
    p.add_argument("--mounts",nargs="+",default=["front:N45","rear:stock"])
    p.add_argument("--rect",type=Path)
    p.add_argument("--models",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.action=="template":
        mounts=dict(x.split(":") for x in a.mounts)
        if len(mounts)!=len(a.mounts):p.error("duplicate camera")
        template(a.csv,mounts)
        return
    if not a.rect or not a.out: p.error("need --rect and --out")
    with a.csv.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if a.action=="click":
        annotate(rows,a.rect,a.out)
        return
    if not a.models or not rows: p.error("need --models directory and filled target rows")
    results={}
    for cam in sorted(set(r["camera"] for r in rows)):
        if cam not in ("front","rear","near"): p.error("unsupported camera")
        results[cam]=fit([r for r in rows if r["camera"]==cam],
            read(a.rect/cam/"index.json"),read(a.models/(cam+".json")))
    if "near" in results and "front" in results and results["front"][0]["mount"]!="stock":
        p.error("use front:stock on D54")
    a.out.mkdir(parents=True,exist_ok=False)
    for cam,(cal,report) in results.items():
        write(a.out/(cam+".json"),cal)
        print(cam,report)
    write(a.out/"errors.json",{k:v[1] for k,v in results.items()})


if __name__=="__main__":
    main()
