"""Synthetic board render, not footage. --pdf exercises the delivered printable artwork."""
from __future__ import annotations
import argparse,json,math,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from . import grid
from .layout import ROOT,anchors,dots,checks,NAMES,family,turn
from .marks import dictionary
from hardware_v3.gap100.matrix import rows,table
from hardware_v3.field import session


@lru_cache(maxsize=4)
def pattern(kind,use_pdf):
    # Canvas (216 <= n < 346, -271 < t <= 271), 10 px/mm.
    if use_pdf:
        i=1 if kind=="FB" else 3
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["pdftoppm","-r","254","-gray","-f",str(i),"-l",str(i+1),
                            str(ROOT/"net_A4.pdf"),str(Path(d)/"page")],check=True)
            files=sorted(Path(d).glob("page-*.pgm"))
            images=[cv2.imdecode(np.fromfile(p,dtype=np.uint8),0) for p in files]
            assert all(abs(im.shape[0]-2970)<=1 and abs(im.shape[1]-2100)<=1 for im in images)
            return np.vstack((images[0][120:2830,140:1440],images[1][140:2850,140:1440]))
    im=np.full((5420,1300),255,np.uint8)
    for tag,(x,y) in anchors(kind).items():
        i,j=int((x-216)*10),int((271-y)*10)
        im[j-75:j+75,i-75:i+75]=cv2.aruco.generateImageMarker(dictionary(),tag,150)
    for x,y in np.vstack([dots(kind),checks(kind)]):
        cv2.circle(im,(round((x-216)*10),round((271-y)*10)),10,0,-1)
    return im


def intrinsics(hf,vf):
    return np.array([[960/math.tan(math.radians(hf/2)),0.,959.5],
        [0.,540/math.tan(math.radians(vf/2)),539.5],[0.,0.,1.]])


def scene(cam="front",pitch=31.,yaw=0.,use_pdf=False,board=None,native=(102.,67.),rect=(98.,63.)):
    k=family(cam)
    dx=116. if k=="FB" else 139.
    c=math.cos(math.radians(pitch));s=math.sin(math.radians(pitch))
    cy=math.cos(math.radians(yaw));sy=math.sin(math.radians(yaw))
    K=intrinsics(*native)
    P=intrinsics(*rect)
    lens=dict(camera=cam,profile=dict(size=[1920,1080],id="fake-"+cam,optics="pinhole"),
              model="pinhole",source="synthetic",K=K.tolist(),D=[[0.]]*5,
              rectified_K=P.tolist(),reject=[])
    transform=np.array([[sy,-cy,-dx*sy],[-cy*s,-sy*s,223*c+dx*s*cy],[cy*c,sy*c,223*s-dx*c*cy]])
    H=K@transform
    # Apply a perspective transform to the actually printed boards (or the in-memory template).
    M=H@np.array([[.1,0.,216.05],[0.,-.1,270.95],[0.,0.,1.]])
    im=cv2.warpPerspective(pattern(board or k,use_pdf),M,(1920,1080),
                           flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=235)
    im=cv2.GaussianBlur(im,(5,5),.75)
    rng=np.random.default_rng(43+NAMES.index(cam))
    im=np.clip(im.astype(float)+rng.normal(0.,1.5,im.shape),0.,255.).astype(np.uint8)
    return cv2.cvtColor(im,cv2.COLOR_GRAY2BGR),lens,H


def session_fixture(folder,cam,**kwargs):
    path=Path(folder)
    path.mkdir(parents=True)
    im,lens,H=scene(cam,**kwargs)
    event=dict(camera=cam,sensor_ns=30000000,received_ns=42000000,copied_ns=44000000,sequence=1,
               storage="saved",image="board.png")
    session.write(path/"session.json",dict(schema=1,clock=session.CLOCK,origin_ns=0,
        period_ns=33333333,source="synthetic",sync_mode="off",profiles={cam:lens["profile"]},events=[event]))
    session.write(path/"lens.json",lens)
    session.save_image(path/"board.png",im)
    return H


def trial(path,cam,use_pdf):
    H=session_fixture(path/cam,cam,use_pdf=use_pdf)
    out=path/("fit_"+cam)
    grid.from_session(path/cam,path/cam/"lens.json","board.png",out)
    result=grid.restore(out)
    model=result["model"]
    q=np.c_[result["normal_mm"][None,:].repeat(len(result["left_mm"]),axis=0)[result["valid"]],
            result["left_mm"][:,None].repeat(len(result["normal_mm"]),axis=1)[result["valid"]]]
    uv=result["uv"][result["valid"]].astype(float)
    rect=grid.calibrate.rectify_pixels(model,uv)
    outside=~(((rect>=0.)&(rect<[1919.,1079.])).all(axis=1))
    err=np.linalg.norm(grid.project(uv,np.linalg.inv(H))-q,axis=1)
    return result,dict(camera=cam,source="synthetic",valid_samples=len(q),outside_rect=int(outside.sum()),
        truth_p95_mm=round(float(np.percentile(err,95)),5),truth_max_mm=round(float(np.max(err)),5),
        fit=result["report"]["n_fit"],holdout_global=result["report"]["held_global"],
        holdout_grid=result["report"]["held_grid"])


def coverage(solutions):
    choices=[]
    angles=np.arange(360)*math.pi/180.
    around=33.5*np.c_[np.cos(angles),np.sin(angles)]
    panel=[]
    for row in rows():
        if row["gap_mm"] not in (99,100):continue
        point=np.array([row["x_forward_mm"],row["y_left_mm"]])
        panel.append(row)
        choices.append(np.vstack((point,point+around)))
    support={key:[] for key in ("native","rect")}
    for j,solution in enumerate(solutions):
        p=np.array([turn(x,y,(-j)%4) for x,y in np.vstack(choices)])
        uv=grid.world_to_raw(solution,p)
        valid=np.isfinite(uv).all(axis=1)
        support["native"].append(valid.reshape(len(choices),-1))
        limited=valid.copy()
        rp=grid.calibrate.rectify_pixels(solution["model"],uv[valid])
        limited[valid]=((rp>=1.)&(rp<[1918.,1078.])).all(axis=1)
        support["rect"].append(limited.reshape(len(choices),-1))
    out=[]
    for i,row in enumerate(panel):
        entry=dict(case_id=row["case_id"],gap_mm=row["gap_mm"])
        for key,masks in support.items():
            s=np.array(masks)[:,i,:]
            entry[key+"_center"]=int(np.any(s[:,0]))
            entry[key+"_rim_360"]=int(np.any(s.all(axis=1)))
            entry[key+"_cameras"]="|".join(np.asarray(NAMES)[s[:,0]])
        out.append(entry)
    return out


def build(folder,pdf):
    with tempfile.TemporaryDirectory() as d:
        trials=[trial(Path(d),cam,pdf) for cam in NAMES]
    cases=coverage([trial[0] for trial in trials])
    report=dict(source="synthetic",rendered_pdf=pdf,model="102x67 native, 98x63 rectified canvas",
                camera=[trial[1] for trial in trials],groups={})
    for g in (99,100):
        part=[r for r in cases if r["gap_mm"]==g]
        report["groups"][str(g)]={k:sum(r[k] for r in part) for k in part[0]
                                   if k.endswith("_center") or k.endswith("_rim_360")}
    print(report["groups"])
    folder.mkdir(exist_ok=True,parents=True)
    table(folder/"synthetic.csv",cases)
    (folder/"synthetic.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--pdf",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    build(a.out,a.pdf)
