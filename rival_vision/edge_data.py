"""Visible-mask labels for the immutable paired-camera fixture.

Keep the original rendering code and its RNG. A local binding intercepts only
polygon draws and projected disk overlays to record a pre-blur instance mask.
No raw masks or geometry are passed into inference.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import FunctionType

import cv2
import numpy as np

from . import scenes as s

SPLITS = {"train":(8210000,4800),"val":(8220000,640),"hold":(8230000,800)}
CACHE = s.ROOT/"cache"/"edge"
ROOT = s.OUT/"edge"
H,W = s.H,s.W


class Mask:
    def __init__(self,erase=False):
        self.erase = erase
        self.data = np.zeros((H,W),np.uint8)

    def __getattr__(self,key):
        return getattr(cv2,key)

    def fillConvexPoly(self,im,face,color):
        cv2.fillConvexPoly(self.data,face,1)
        if self.erase:
            return im
        return cv2.fillConvexPoly(im,face,color)

    def polylines(self,im,pts,closed,color,width):
        cv2.polylines(self.data,pts,closed,1,width)
        if self.erase:
            return im
        return cv2.polylines(im,pts,closed,color,width)

    def ellipse(self,im,center,axes,angle,start,end,color,width):
        cv2.ellipse(self.data,center,axes,angle,start,end,0,width)
        return cv2.ellipse(im,center,axes,angle,start,end,color,width)


def render(seed,pose,present=True,novel=False,*,erase=False):
    mask = Mask(erase)
    draw = FunctionType(s.scene.__code__,dict(s.scene.__globals__,cv2=mask))
    image,tag = draw(seed,novel,present,pose)
    return image,tag,mask.data


def target(tag,mask):
    # Visible-box centre for every proposal. The label intentionally contains
    # no extrapolated point for the old ground-centre projection API.
    area = cv2.countNonZero(mask)
    x,y,w,h = cv2.boundingRect(mask)
    supported = area>=256 and w>=8 and h>=8
    kind = (0 if not tag[7] else 1 if not area else 2 if not supported
            else 3 if not tag[0] else 4)
    return np.array([supported,x+w/2,y+h/2,x,y,x+w,y+h,kind,area,*tag[8:10],
                     *tag[1:3],tag[13],tag[14]],np.float32)


def sample(seed,*,erase=False):
    r = np.random.default_rng([seed,817])
    depth = r.uniform(181.,590.)
    lateral = r.uniform(-1,1)*r.choice([280.,520.,775.])
    angle = 0. if depth<205. or r.random()<.85 else r.uniform(-.11,.11)
    img,tag,mask = render(seed,(depth,lateral,angle),bool(r.random()>=.12),bool(seed%2),erase=erase)
    return img,target(tag,mask)


def prepare(folder):
    from .cross_probe_run import resources
    cv2.setNumThreads(1)
    folder.mkdir(exist_ok=True,parents=True)
    for split,(first,n) in SPLITS.items():
        path = folder/(split+".npz")
        if path.exists():
            raise FileExistsError(path)
        # Stream into the uncompressed archive rather than holding an entire training split in RAM.
        tmp = folder/(split+".partial")
        with tmp.open("xb") as out:
            import zipfile
            with zipfile.ZipFile(out,"w") as z:
                tags = np.empty((n,15),np.float32)
                with z.open("images.npy","w") as stream:
                    np.lib.format.write_array_header_1_0(stream,dict(descr="|u1",fortran_order=False,shape=(n,H,W,3)))
                    for i in range(n):
                        if i%100==0:
                            resources()
                        im,tags[i] = sample(first+i)
                        stream.write(im.tobytes())
                with z.open("labels.npy","w") as stream:
                    np.lib.format.write_array(stream,tags)
        tmp.rename(path)
        print(split,n,np.bincount(tags[:,7].astype(int),minlength=5).tolist(),flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path,nargs="?",default=CACHE)
    prepare(**vars(cli.parse_args()))
