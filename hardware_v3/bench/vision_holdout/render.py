"""Frozen test data. Neither a training source nor a model selection set."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import subprocess as sp
import tempfile,struct,json,hashlib
import cv2
import numpy as np
from rival_vision.scenes import W,H,scene,project
from .layout import M,layout,zdisks
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parent
DST=ROOT.parents[2]/"rival_vision"/"cache"/"cad.npz"
N,NPOS,NFULL,S=240,208,176,2
PAINT=[[28,63,210],[218,111,44],[55,172,63],[58,201,229],[210,211,212],[46,50,57],[197,79,190],[128,126,123]]


def frames(proc):
    with np.load(ROOT/"mesh.npz") as z:
        v,faces,kind=z["xyz"],z["faces"],z["kind"]
    proc.stdin.write(struct.pack("<6i",W,H,len(v),len(faces),NPOS,S))
    proc.stdin.write(faces.astype("<i4").tobytes())
    t=v[faces]
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
    rng=np.random.default_rng(862001)
    seed=860000
    for i in range(N):
        present=i<NPOS
        clipped=NFULL<=i<NPOS
        while True:
            a=rng.uniform(-np.pi,np.pi)
            x=rng.uniform(268,335) if clipped and i%2 else rng.uniform(540,2480)
            y=rng.uniform(-.79,.79)*min(x,1350)
            if clipped and not i%2:
                x=rng.uniform(450,1030)
                y=x*rng.uniform(.98,1.16)*rng.choice([-1,1])
            r=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
            center=project(np.array([x,y,0.]),M)
            if not present:
                box=np.zeros(4)
                visible=False
                break
            world=v.copy();world[:,:2]=v[:,:2]@r+[x,y]
            uv=project(world,M)
            box=np.r_[uv.min(0),uv.max(0)]
            visible=min(*box[:2],W-box[2],H-box[3])>=2 and 0<center[1]<H
            if visible!=clipped: break
        while True:
            seed+=1
            far,left,xy=layout(seed)
            if not present:break
            if x+210<far and 210-left<y<1790-left and not (np.abs((xy-[x,y])@r.T)<181).all(1).any():break
        im,b=scene(seed,target=False,pose=(x,y,a))
        assert np.allclose(b[1:3],center)
        occ=area=0
        if present:
            d=world@M[2,:3]+M[2,3]
            assert d.min()>1.
            palette=np.array([PAINT[i%8],[131,138,139],[68,70,75],[26,29,32],[109,114,121],PAINT[i%8],[65,95,45],[55,47,49],[42,43,45]])
            shade=(.78+.29*(n@np.array([np.cos(a+.7),-np.sin(a+.7),.74])))[:,None]
            color=np.clip(palette[kind]*shade*rng.uniform(.78,1.12),0,255).astype(np.uint8)
            proc.stdin.write(np.column_stack((uv,d)).astype("<f4").tobytes())
            proc.stdin.write(color.tobytes());proc.stdin.flush()
            size=W*H*S*S
            img=np.frombuffer(proc.stdout.read(size*3),np.uint8).reshape(H*S,W*S,3)
            depth=np.frombuffer(proc.stdout.read(size*4),"<f4").reshape(H*S,W*S)
            mask=depth>zdisks(xy).repeat(S,0).repeat(S,1)
            area=np.count_nonzero(mask)
            occ=np.count_nonzero(depth)-area
            assert area>0
            alpha=cv2.resize(mask.astype(np.float32),(W,H),interpolation=cv2.INTER_AREA)
            layer=cv2.resize(img*mask[...,None],(W,H),interpolation=cv2.INTER_AREA)
            im=np.clip(im*(1-alpha[...,None])+layer,0,255).astype(np.uint8)
        tag=np.array([visible,*center,*box,present,x,y,31.,240.,1.,4,seed],np.float32)
        yield im,tag,dict(frame=i,seed=seed,rad=float(a),paint=i%8 if present else None,visible_samples=int(area),disk_occluded_samples=int(occ))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"zbuffer.exe"
        sp.run(["gcc","-O3","-std=c99",str(ROOT/"raster.c"),"-o",str(exe),"-lm"],check=True)
        with sp.Popen([str(exe)],stdin=sp.PIPE,stdout=sp.PIPE) as p:
            images,labels,manifest=zip(*frames(p))
            assert p.wait()==0
    images=np.stack(images);labels=np.stack(labels)
    assert images.shape==(N,H,W,3) and images.dtype==np.uint8
    assert labels.shape==(N,15) and labels.dtype==np.float32 and np.isfinite(labels).all()
    assert labels[:,0].sum()==NFULL and labels[:,7].sum()==NPOS
    assert np.allclose(project(np.c_[labels[:,8:10],np.zeros(N)],M),labels[:,1:3],atol=.0001)
    DST.parent.mkdir(exist_ok=True)
    tmpfile=DST.with_suffix(".partial.npz")
    np.savez(tmpfile,images=images,labels=labels)
    with np.load(tmpfile) as z:
        assert np.array_equal(z["images"],images) and np.array_equal(z["labels"],labels)
    if DST.exists():
        assert hashlib.sha256(tmpfile.read_bytes()).digest()==hashlib.sha256(DST.read_bytes()).digest(), "Existing frozen test archive differs"
        tmpfile.unlink()
    else:
        tmpfile.replace(DST)
    info=dict(sha256=hashlib.sha256(DST.read_bytes()).hexdigest(),bgr=PAINT,full=NFULL,cropped=NPOS-NFULL,empty=N-NPOS,
              partially_occluded=sum(int(row["disk_occluded_samples"]>0) for row in manifest))
    print(info,flush=True)
    (ROOT/"manifest.json").write_text(json.dumps(dict(info,frames=manifest),indent=2),"utf8")
    idx=sorted(range(NFULL),key=lambda j:labels[j,8])
    cv2.imwrite(str(ROOT/"sample.png"),np.vstack([np.hstack(images[l]) for l in ([idx[0],idx[8],idx[19]],[idx[48],idx[92],idx[-1]],[176,177,208])]))
if __name__=="__main__":main()
