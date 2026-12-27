"""Counterfactual visibility stress test on the same GPU boards.

Restricts existing simulated detections only, so this cannot recover objects
that the original shader already erased. The tracker treats these as misses.
"""
import argparse
import json
from pathlib import Path
from math import radians,cos,sin,tan,sqrt
from time import monotonic

import torch
import warp as wp

from strategy_v2.feint_arena import Games,ROOT,config,digest,save,RIVALS
from strategy_v2.mind_eval import OUT,SETTINGS
from strategy_v2.exit_report import _pooled
from strategy_v2.exit_stats import _count
from strategy_v2.feint_report import comparison,summary

CHOICES=("sim","dual","quad")
MECH=ROOT.parent/"hardware_v3"/"mechanical"


def seen(d,xverse,offset,tilt=31.,height=240.):
    # Pin-hole image of the z=17 mm disk plane, each frustum half-space
    # eroded by the 33.5 mm disk radius in ground coordinates.
    angle=radians(tilt)
    z=height-17.
    a=d-offset
    near=z/tan(angle+radians(33.5))
    hw=tan(radians(51))
    side=hw*(a*cos(angle)+z*sin(angle))-33.5*sqrt(1.+(hw*cos(angle))**2)
    return (a>near+33.5)&(xverse<side)


class OpticalArena(Games):
    def tick(self,t):
        if t==0 or (3*t)//4!=(3*(t-1))//4:
            cars,dets,_,_=self.arena.observe()
            raw=wp.to_torch(dets)
            p=raw[self.slots]
            x,y=(p[:,:,:2]-wp.to_torch(cars)[self.slots][:,None,:2]).abs().unbind(-1)
            valid=p[:,:,0]>=0
            two=seen(x,y,116.)
            four=two|seen(y,x,139.)
            keep=(self.kind==0)|two|((self.kind==2)&four)
            self.counter[:,0]+=valid.sum(1)
            self.counter[:,1]+=(valid&keep).sum(1)
            p[:,:,0].masked_fill_(~keep,-1.)
            raw[self.slots]=p
        super().tick(t)


@torch.no_grad()
def run(tag):
    start=monotonic()
    seed,n,dr=SETTINGS[tag]
    args=argparse.Namespace(seed=seed,layouts=n,dr=dr)
    pairs=[("read",b) for _ in CHOICES for b in RIVALS]
    out=OUT/("optics_"+tag)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"games.json").exists():
        raise FileExistsError(out)
    info=config(args,pairs)
    goldsrc=OUT/(tag+"_gold")/"ppo.json"
    gp=json.loads(goldsrc.with_name("manifest.json").read_text("utf8"))
    assert (gp["first_seed"],gp["layouts"],gp["dr"],gp["opponents"])==(seed,n,dr,RIVALS)
    geo=json.loads((MECH/"geometry_quad.json").read_text("utf8"))
    assert geo["camera_aim_xz_mm"]==[116.,240.] and geo["camera_theta_deg"]==31.
    info.update(choices=CHOICES,primary="quad vs dual, visibility stress only",
                mount=digest(MECH/"geometry_quad.json"),source=digest(Path(__file__)),gold=digest(goldsrc))
    save(out/"manifest.json",info)
    gold=json.loads(goldsrc.read_text("utf8"))
    g=OpticalArena(n*2*len(pairs),shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        g.kind=(g.idx//(len(RIVALS)*n*2))[:,None]
        g.counter=torch.zeros((g.n,2),device=g.device,dtype=torch.long)
        for t in range(g.arena.max_control_steps):
            g.tick(t)
            if t%400==399:
                torch.cuda.synchronize()
                print(tag,t+1,round(monotonic()-start,1),"seconds",flush=True)
        result=g.result({k:gold[k]*len(CHOICES) for k in ("winner","valid")})
        data={k:v.tolist() for k,v in result.items()}
        data.update(count=g.counter.tolist(),seconds=round(monotonic()-start,2))
        save(out/"games.json",data)


def report():
    blocks=[]
    for label in ("standard","dr"):
        d=json.loads((OUT/("optics_"+label)/"games.json").read_text("utf8"))
        def get(key):
            v=torch.tensor(d[key],device="cuda")
            return v.reshape(3,-1,*v.shape[1:])
        p=get("points").float()
        p[p<0]=float("nan")
        blocks.append(dict(p=p,risk=get("risk"),reg=get("regular"),count=get("count"),
                           n=SETTINGS[label][1],arms=CHOICES))
    out={}
    for name,ds in (("standard",blocks[:1]),("dr",blocks[1:]),("combined",blocks)):
        z={}
        for i,k in enumerate(CHOICES):
            p,r,g,c=[torch.cat([d[a][i] for d in ds]) for a in ("p","risk","reg","count")]
            counts=c.sum(0)
            z[k]=dict(**summary(p,r,g),retention=float(counts[1]/counts[0]),
                      in_view=int(counts[0]),after_clip=int(counts[1]))
        result=comparison(ds,"quad","dual")
        out[name]=dict(raw=z,paired=result)
        print(name,[(a,v["wins"],v["valid"],round(v["retention"],3)) for a,v in z.items()],
              result["pp"],result["ci"])
    save(OUT/"optics_report.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["standard","dr","report"])
    a=p.parse_args().action
    report() if a=="report" else run(a)
