"""Synthetic ground-centre keypoints for an unmarked opposing robot.
Camera x is forward, y is image-right. Positions below are mm from the lens.
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
import math

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
W,H=320,192
FX=W/2/math.tan(math.radians(51))
FY=H/2/math.tan(math.radians(33.5))
SPLITS={"train":(210000,3100),"val":(310000,420),"test":(410000,640),"novel":(510000,640)}
BOX=np.array([(x,y,z) for z in (0,1) for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))],float)
FACES=np.array([[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]])
Y,X=np.mgrid[:H,:W].astype("float32")


def intrinsics(tilt=31.,height=240.,f=1.):
    c,s=np.cos(np.radians(tilt)),np.sin(np.radians(tilt))
    # [x, y, z, 1] -> [u*d, v*d, d]
    D=np.array([c,0,-s,height*s])
    return np.stack([np.array([0,FX*f,0,0])+W/2*D,
                     FY*f*np.array([-s,0,-c,height*c])+H/2*D,D])


def project(points,m):
    uv=points@m[:,:3].T+m[:,3]
    return uv[...,:2]/np.maximum(uv[...,2:],1.)


def scene(seed,novel=False,target=None,pose=None):
    r=np.random.default_rng(seed)
    u=r.uniform
    present=r.random()<.8 if target is None else target
    tilt,height,f=(u(27,35),u(226,257),u(.94,1.06)) if pose is None else (31.,240.,1.)
    M=intrinsics(tilt,height,f)
    if pose is not None:
        x,y,angle=pose
    else:
        x=u(285,1100) if r.random()<.45 else u(995,2640)
        y=u(-.94,.94)*min(x,1440)
        angle=u(-.76,.76) if r.random()<.45 else u(-.08,.08)
    depth,width=u(195,299),u(202,299)
    rot=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    far=u(max(1200,x+220 if present else 0),2950)
    lwall=min(u(300,1640),max(260,1740-y)) if present else u(350,1620)
    lwall=max(lwall,-y+222) if present else lwall
    c,s=np.cos(np.radians(tilt)),np.sin(np.radians(tilt))
    v=(Y-H/2)/(FY*f)
    scale=height/np.maximum(s+c*v,.001)
    gx=scale*(c-s*v)
    gy=scale*((X-W/2)/(FX*f))
    floor=(gx<=far)&(gy>=-lwall)&(gy<=2000-lwall)
    ground=r.integers(115,233,3).astype(float)
    if r.random()<.4: ground[:]=ground.mean()
    im=np.zeros((H,W,3),np.uint8)
    im[:]=r.integers(34,231,3)
    im[floor]=ground
    im[floor & (gx>far-360) & (np.abs(gy+lwall-1000)<380)]=r.choice([[41,45,200],[226,226,226],[201,83,45]])
    stripe=(np.abs(gx-far+1500)<9)|(np.abs(gy+lwall-1000)<7)
    im[floor&stripe]=r.integers(40,193,3)
    # Varied high-contrast seams and hardware above the walls.
    for _ in range(r.integers(2,10)):
        a,b=map(int,r.integers([0,0],[W,23]))
        cv2.rectangle(im,(a,b),(a+int(u(5,68)),b+int(u(3,14))),r.integers(0,255,3).tolist(),-1)
    # Perspective-projected dark disks and red/white surface markings.
    n=int(r.integers(6,33))
    xx=u(165,far-45,n)
    yy=u(45-lwall,1955-lwall,n)
    disks=project(np.c_[xx,yy,np.full(n,17.)],M)
    def tokens(front):
        for i in np.argsort(-xx):
            a,b=disks[i]
            if a < -25 or a>W+25 or b>H+22:continue
            if present and ((xx[i]<x-depth*.5)!=front or
                            (abs(xx[i]-x)<depth*.6 and abs(yy[i]-y)<width*.62)):continue
            if not present and front:continue
            z=xx[i]*c+(height-17)*s
            rx=max(1,round(33.5*FX*f/z))
            ry=max(1,round(33.5*FY*f*(height-17)/z**2))
            px=(int(a),int(b))
            cv2.ellipse(im,(px[0],px[1]+max(1,ry//3)),(rx,ry),0,0,360,(14,15,14),-1)
            cv2.ellipse(im,px,(rx,ry),0,0,360,(44,42,41),-1)
            cv2.ellipse(im,px,(rx//2,ry//2),0,0,330,(38,41,202) if i%2 else (215,211,218),1)
    tokens(False)
    bbox=np.zeros(4)
    center=project(np.array([x,y,0.]),M)
    style=int(r.integers(3)) if not novel else 3
    if present:
        pts=[]
        def box(length,w,z0,z1,color,dx=0,dy=0):
            world=BOX*np.array([length*.5,w*.5,z1-z0])+np.array([dx,dy,z0])
            world[:,:2]=world[:,:2]@rot+np.array([x,y])
            uv=project(world,M)
            pts.append(uv)
            order=np.argsort(-world[FACES,0].mean(1))
            for j in order:
                if j==4 and z1>height: continue
                face=uv[FACES[j]].round().astype("int32")
                val=np.clip(np.asarray(color)*[.70,.55,.70,.98,1.18][j],0,255)
                cv2.fillConvexPoly(im,face,val.astype(int).tolist())
                if length>105:
                    cv2.polylines(im,[face],True,(val*.72).astype(int).tolist(),1)
        color=r.integers(19,239,3)
        if r.random()<.46:color[:]=int(u(16,248))
        shade=r.integers(18,104,3)
        if style==0:
            box(depth,width,3,u(85,183),color)
            box(depth*.68,width*.71,76,195,shade)
        elif style in (1,2):
            for a in (-1,1):
                box(depth*.90,width*.15,2,77,shade,dy=a*width*.409)
            h=u(95,138)
            box(depth*.96,width*.93,52,h,color)
            if style==2:box(10,width,3,h+5,shade,-depth*.474)
            box(depth*.53,width*.63,h,h+39,shade)
            for a in (-1,1):
                box(19,19,h,h+67,color,dy=a*width*.31)
            box(depth*.76,width*.75,h+65,h+76,color)
        else:
            box(depth*.88,width*.86,5,90,shade)
            for i in (-1,1):
                box(depth,width*.09,3,178,color,dy=i*.45*width)
            box(depth,width,164,176,[170,166,168])
            box(depth*.56,width*.46,176,229,shade)
        if r.random()<.82:
            box(42,61,176,u(206,267),r.integers(0,160,3))
        pts=np.concatenate(pts)
        bbox=np.r_[pts.min(0),pts.max(0)]
    tokens(True)
    # Pixel-domain sensor degradation, with harder blur on held-out geometry.
    grad=u(-.21,.21)*X/W+u(-.14,.14)*Y/H+u(.74,1.18)
    im=np.clip(im*grad[:,:,None]+r.normal(0,u(1,6 if not novel else 9),(H,W,1)),0,255).astype("uint8")
    if r.random()<.65 or novel:
        im=cv2.GaussianBlur(im,(3,3),u(.45,1.55))
    if r.random()<.18 or (novel and r.random()<.4):
        length=int(r.integers(3,8))
        im=cv2.blur(im,(length,1))
    # Strictly incomplete silhouettes are negative training examples.
    visible=present and min(*bbox[:2],W-bbox[2],H-bbox[3])>=2. and 0< center[1]<H
    tag=np.array([visible,*center,*bbox,present,x,y,tilt,height,f,style,seed],np.float32)
    return im,tag


def generate():
    cv2.setNumThreads(1)
    folder=ROOT/"cache"
    folder.mkdir(exist_ok=True)
    for label,(seed,n) in SPLITS.items():
        target=folder/(label+".npz")
        if target.exists(): continue
        imgs=np.empty((n,H,W,3),np.uint8)
        tags=np.empty((n,15),np.float32)
        for j in range(n):
            imgs[j],tags[j]=scene(seed+j,novel=label=="novel")
        np.savez(target,images=imgs,labels=tags)
        print(label,n,int(tags[:,0].sum()),flush=True)


if __name__=="__main__":
    generate()
