"""Inter-command timing and one-step free-motion replay of G19. No camera, GPU or serial."""
from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np

from hardware_v3.electronics.chassis_link import body_velocity,tx
from hardware_v3.electronics.delivery import CONTROL,STEP,BEAT,MS,arrivals,history
from hardware_v3.stop.log import actual_velocity

ROOT=Path(__file__).resolve().parent
N=400
SUBSTEPS=CONTROL//STEP


def schedule(ready_ms,offset_ms=0,on_ready=False,n=N):
    """Delay to the first gate opportunity, rounded forward to the physics grid."""
    ready=[i*CONTROL+ready_ms*MS for i in range(n)]
    received=arrivals(ready,offset=offset_ms*MS,on_ready=on_ready)
    if any(t>(i+1)*CONTROL for i,t in enumerate(received)):
        raise ValueError("one-slot model needs a longer command history")
    ticks=np.array([(t-i*CONTROL+STEP-1)//STEP for i,t in enumerate(received)],np.int32)
    # Independent sample-and-hold reference at each physics tick.
    used=np.fromiter(history(received),np.int32).reshape(n,SUBSTEPS)
    if not np.array_equal(used,np.arange(n)[:,None]-(np.arange(SUBSTEPS)<ticks[:,None])):
        raise ValueError("ambiguous dispatch history")
    return ticks


def load(domain):
    f=ROOT/"results/g19/test"/domain/"ppo.npz"
    meta=json.loads(f.with_suffix(".json").read_text("utf8"))
    if (meta["train"] or meta["tag"]!=domain or meta["key"]!="ppo" or
            sha256(f.read_bytes()).hexdigest()!=meta["raw"]):
        raise ValueError("archive changed")
    with np.load(f,allow_pickle=False) as a:
        active,side=a["active"],a["side"].astype(int)
        if (not a["valid"].all() or a["health"].any() or active.shape!=(meta["n"],N)
              or active.dtype!=bool or not np.isin(side,[0,1]).all() or
              (active[:,1:]&~active[:,:-1]).any()):
            raise ValueError("unexpected trajectories")
        i,t=np.nonzero(active)
        # The archive sorts requests candidate-first. qvel stays in arena seat order.
        v=a["velocity"].reshape(len(side),N,2,2)[i,t,side[i]].astype(float)*1000.
        c=a["cmd"][i,t,0]
    if not np.isfinite(v).all() or not np.isfinite(c).all():
        raise ValueError("non-finite input")
    return t,v,c,meta["raw"]


def wire(c):
    out=[]
    for x,y in c.tolist():
        u,v,r=actual_velocity(tx(*body_velocity(x,y,0.,0.,.65)))
        if r or abs(u)+abs(v)>650:
            raise ValueError("unsupported heading or budget")
        out.append((u,-v))
    return np.asarray(out,dtype=float)


def simulate(initial,prev,target,ticks):
    """One independent 150 ms transition, nominal ArenaV2 accel in mm/s², no contacts."""
    if (initial.shape!=prev.shape or initial.shape!=target.shape or initial.shape!=(len(ticks),2)
            or not np.issubdtype(ticks.dtype,np.integer) or (ticks<0).any() or (ticks>SUBSTEPS).any()):
        raise ValueError("bad state or timing")
    dt=STEP/1e9
    v=initial.astype(float,copy=True)
    p=np.zeros_like(v)
    for k in range(SUBSTEPS):
        error=np.where((ticks>k)[:,None],prev,target)-v
        norm=np.sqrt(error[:,0]**2+error[:,1]**2)
        gain=dt*np.minimum(1/.035,1800./np.maximum(norm,1e-5))
        v+=gain[:,None]*error
        p+=dt*v
    return p


def stats(x):
    if not len(x):
        return None
    q=np.percentile(x,[50,95,99,100])
    return dict(n=len(x),mean=float(np.mean(x).round(4)),p50=round(float(q[0]),4),
                p95=round(float(q[1]),4),p99=round(float(q[2]),4),maximum=round(float(q[3]),4))


def analysis():
    records=[load(d) for d in ("fixed","noise")]
    t,v,c=(np.concatenate([z[j] for z in records]) for j in range(3))
    target=wire(c)
    prev=np.roll(target,1,axis=0)
    prev[t==0]=0.
    opposite=(prev*target).sum(axis=1)<0
    ideal=simulate(v,prev,target,np.zeros_like(t))
    profiles={"at_ready_5":schedule(5,on_ready=True),
              "periodic_5":schedule(5),"at_ready_20":schedule(20,on_ready=True),
              "periodic_20":schedule(20),"periodic_60":schedule(60),
              "one_tick":np.full(N,SUBSTEPS,np.int32)}
    data=dict(scope="one-step free response, archived starting velocities, no contacts",
              sha256={d:r[3] for d,r in zip(("fixed","noise"),records)},
              active=len(t),initial=int((t==0).sum()),opposite=int(opposite.sum()),profiles={})
    for name,profile in profiles.items():
        delays=profile[t]
        diff=np.linalg.norm(simulate(v,prev,target,delays)-ideal,axis=1)
        data["profiles"][name]=dict(dispatch_cycle_ms=(profile[:4]*5).tolist(),
                                    delay_ms=stats(delays*5),delta_mm=stats(diff),
                                    change_mm=stats(diff[np.any(prev!=target,axis=1)]),
                                    opposite_mm=stats(diff[opposite]))
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    result=analysis()
    out=p.parse_args().out
    if out:
        out.parent.mkdir(exist_ok=True,parents=True)
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    for k,v in result["profiles"].items():
        print(k,v["dispatch_cycle_ms"],"P95 mm",v["delta_mm"]["p95"],v["opposite_mm"]["p95"])
