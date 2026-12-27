"""Overhead bench tracking. Mark the piece itself, never the pushing plate."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import argparse
import numpy as np
import cv2
from hardware_v3.field.session import load,clean,STALE_NS
from hardware_v3.field.calibrate import prepare,frame


ANCHORS=np.array([[0,0],[300,0],[300,200],[0,200]],np.float32)
CHECK=(150.,0.)
UNIT=np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def side(i):
    return 15 if i==4 else 24


def sheet():
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
           '<rect width="210" height="297" fill="white"/>',
           '<text x="15" y="20" font-size="6">HAND SLED   /   ArUco 4x4_50   /   A4 at 100%</text>']
    for i in range(6):
        x,y=38+65*(i%3),60+65*(i//3)
        m=side(i)/6.
        cells=cv2.aruco.generateImageMarker(dictionary(),i,6)
        parts.append(f'<g transform="translate({x},{y})"><rect x="{-4*m}" y="{-4*m}" width="{8*m}" height="{8*m}" stroke="#aaa" stroke-width=".1" fill="white"/>')
        for r,c in np.argwhere(cells==0):
            parts.append(f'<rect x="{(c-3)*m}" y="{(r-3)*m}" width="{m}" height="{m}"/>')
        parts.append(f'<text y="23" text-anchor="middle" font-size="4">ID {i}  /  {side(i)} mm</text></g>')
    parts+=['<path d="M55 180h100 M55 178v4 M155 178v4" stroke="black" stroke-width=".25"/>',
            '<text x="105" y="190" text-anchor="middle" font-size="5">100 mm</text>']
    for i,msg in enumerate(("Anchor centers (mm) in the target top plane",
            "0 (0, 0)       5 (150, 0)       1 (300, 0)",
            "3 (0, 200)                         2 (300, 200)",
            "4 moves with the chess piece. Push toward +X.",
            "Cut on light gray. Keep the white quiet zone.")):
        parts.append(f'<text x="15" y="{210+12*i}" font-size="5">{msg}</text>')
    return "\n".join(parts+["</svg>",""])


def project(H,p):
    return cv2.perspectiveTransform(np.array(p,np.float32).reshape(-1,1,2),H).reshape(-1,2)


def locate(im,detector):
    corners,ids,_=detector.detectMarkers(im)
    if ids is None or sorted(ids.ravel())!=list(range(6)): return None
    quads={int(i):c.reshape(4,2) for i,c in zip(ids.ravel(),corners)}
    centers=[]
    for i in range(6):
        q=quads[i]
        if np.min(np.linalg.norm(np.roll(q,1,axis=0)-q,axis=1))<22: return None
        centers.append(project(cv2.getPerspectiveTransform(UNIT,q),[[.5,.5]])[0])
    if not cv2.isContourConvex(np.asarray(centers[:4])): return None
    H=cv2.getPerspectiveTransform(np.asarray(centers[:4]),ANCHORS)
    for i,q in quads.items():
        z=project(H,q)
        sides=np.linalg.norm(np.roll(z,1,axis=0)-z,axis=1)
        if not np.all(np.abs(sides-side(i))<=.15*side(i)): return None
    target,check=project(H,centers[4:])
    if np.linalg.norm(check-CHECK)>2.: return None
    if not (15<target[0]<285 and 15<target[1]<185): return None
    return target.tolist()


def observations(folder,run,model):
    if sha256((Path(folder)/"session.json").read_bytes()).hexdigest()!=run["camera_sha256"]:
        raise ValueError("camera session does not belong to run")
    obj=load(folder)
    rows,errors=clean(obj,"front")
    if errors or obj["source"]!=run["source"] or set(obj["profiles"])!={"front"}:
        raise ValueError("untrusted session or invalid camera times")
    maps=prepare(obj,"front",model)
    cv2.setNumThreads(1)
    det=cv2.aruco.ArucoDetector(dictionary())
    result=[]
    for row in rows:
        t=row["sensor_ns"]
        ok=row["storage"]=="saved" and row["copied_ns"]-t<STALE_NS
        result.append((t,locate(frame(folder,obj,row,maps),det) if ok else None))
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    with ap.parse_args().out.open("x",encoding="utf8") as fp:
        fp.write(sheet())
