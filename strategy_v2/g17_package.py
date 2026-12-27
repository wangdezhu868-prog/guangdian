"""Build a frozen NumPy camera-only G11 bundle. Optional full G17 post-trial on-device replay."""
import argparse
import csv
from io import BytesIO
import numpy as np
from strategy_v2.g17_live import Vision,WEIGHTS
from strategy_v2.g17_run import ROOT,OUT,OLD,TAGS,FT,lock,checked,read,digest,save
from strategy_v2.g15_package import write_zip,SOURCES


def samples():
    rows=[]
    with (OLD/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        source=list(csv.DictReader(f))
    for j,tag in enumerate(TAGS):
        with np.load(OLD/(tag+".npz"),allow_pickle=False) as f:
            z={k:f[k] for k in ("local","tracks","cmd","state","skills","active","side")}
        key=[r["vision_arm"] for r in source[j*480:(j+1)*480]]
        for side in (0,1):
            for branch,name in ((0,"ppo"),(2,"race"),(3,"late")):
                mask=(z["side"]==side)&(np.asarray(key)==name)&z["active"][0,:,FT+4]
                for i in np.flatnonzero(mask)[:2]:
                    skill=-1 if not branch else int(z["skills"][branch,i,FT+4*(branch==3),0])
                    r=dict(local=z["local"][0,i,FT-5:FT+5].copy(),tracks=z["tracks"][0,i,FT-5:FT+5].copy(),
                        cmd=z["cmd"][0,i,FT-5:FT+4,0].copy(),state=z["state"][0,i].copy(),side=side,
                        expected=[{0:0,2:1,3:2}[branch],skill])
                    if branch==2:
                        r["local"][6:]=0.
                        r["tracks"][6:]=0.
                        r["cmd"][5:]=0.
                        r["state"][1]=0.
                    rows.append(r)
    stream=BytesIO()
    np.savez_compressed(stream,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    return stream.getvalue()


def build():
    checked(lock()==read(OUT/"preflight.json")["protocol"],"G17 lock")
    body={"strategy_v2/__init__.py":b"","smoke.py":(ROOT/"g17_smoke.py").read_bytes(),
          "observations.npz":samples(),"README.md":(OUT/"PORTABLE.md").read_bytes()}
    for k in (*SOURCES,"g17_live.py"):
        if k!="g15_extra.py":
            body["strategy_v2/"+k]=(ROOT/k).read_bytes()
    for name in (*WEIGHTS,"g17/plan.json"):
        body["strategy_v2/results/"+name]=(OUT.parent/name).read_bytes()
    write_zip(OUT/"g17_cpu.zip",body,"smoke.py")


def postcheck():
    import time
    from strategy_v2.g17_eval import batch
    seal=read(OUT/"verified.json")
    checked(lock()==seal["protocol"],"Stale archive")
    for k,h in seal["files"].items():
        checked(digest(OUT/k)==h,k)
    observer=Vision()
    stats={}
    for tag in TAGS:
        t0=time.perf_counter()
        z,_,_=batch(tag,False,seal["protocol"])
        counts=np.zeros((2,3),int)
        for arm in (2,3):
            for i,s in enumerate(z["side"]):
                observer.reset()
                chosen=0
                for t in (20,24):
                    k=t-12
                    if not z["active"][arm,i,k]:
                        break
                    r=observer.advise(t,z["local"][arm,i,k-5:k+1],z["tracks"][arm,i,k-5:k+1],
                        z["cmd"][arm,i,k-5:k,0],int(s),z["state"][arm,i,(t-20)//4])
                    if r["skill"] is not None:
                        checked(r["skill"]==z["skills"][arm,i,k,0],"Skill mismatch")
                        chosen=t
                        break
                expected=[] if not chosen else [chosen-12]
                checked(np.flatnonzero(z["override"][arm,i]).tolist()==expected,"Stage mismatch")
                counts[arm-2,{0:0,20:1,24:2}[chosen]]+=1
        print(tag,counts.tolist(),"wall seconds",round(time.perf_counter()-t0,2),flush=True)
        stats[tag]=counts.tolist()
    save(OUT/"observer_checked.json",dict(controllers=3840,source=digest(ROOT/"g17_live.py"),files=digest(OUT/"verified.json"),coverage=stats))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    if parser.parse_args().check:
        postcheck()
    else:
        build()
