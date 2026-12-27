"""Build the offline CPU-only G18 adviser. Historical fixtures only."""
from io import BytesIO
import sys
import numpy as np
from strategy_v2.g18_run import N,OUT,ROOT,SEEDS,seal,read,sha,check,put
from strategy_v2.g18_live import Adviser,WEIGHTS
from strategy_v2.g15_package import SOURCES,write_zip


def fixtures():
    rows=[]
    for tag in SEEDS:
        folder=OUT.parent/"stable294_gold"
        order=np.arange(1536).reshape(8,192)[[2,4,1,3]].reshape(-1)
        with np.load(folder/(tag+"_ppo.npz"),allow_pickle=False) as f:
            z={k:f[k][order] for k in ("local","tracks","cmd","side","state","active")}
        m=Adviser(N)
        for j,t in enumerate((20,24)):
            h=slice(j*4,j*4+6)
            m.advise(t,z["local"][:,h],z["tracks"][:,h],z["cmd"][:,t-5:t,0],
                     z["side"],z["state"][:,j],z["active"][:,t],m.taken>0)
        for s in (0,1):
            for offer,take in ((0,0),(20,0),(20,20),(24,0),(24,24)):
                cond=(z["side"]==s)&(m.taken==take)&(m.offered==offer)&z["active"][:,24]
                for i in np.flatnonzero(cond)[:3]:
                    r=dict(local=z["local"][i].copy(),tracks=z["tracks"][i].copy(),cmd=z["cmd"][i,15:24,0].copy(),
                        state=z["state"][i].copy(),side=s,offer=offer,take=take,fast=m.fast[i],response=m.response[i])
                    if offer==20:
                        r["local"][6:]=0.
                        r["tracks"][6:]=0.
                        r["cmd"][5:]=0.
                        r["state"][1]=0.
                    rows.append(r)
    stream=BytesIO()
    np.savez_compressed(stream,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    return stream.getvalue()


def bundle():
    seal()
    body={"README.md":(OUT/"PORTABLE.md").read_bytes(),"strategy_v2/__init__.py":b"",
          "smoke.py":(ROOT/"g18_smoke.py").read_bytes(),"tests.npz":fixtures()}
    for name in (*SOURCES,"g18_live.py"):
        if name!="g15_extra.py":
            body["strategy_v2/"+name]=(ROOT/name).read_bytes()
    for k in (*WEIGHTS,"g18/mind.npz","g18/effect.npz","g18/fit.json","g18/plan.json"):
        body["strategy_v2/results/"+k]=(OUT.parent/k).read_bytes()
    write_zip(OUT/"g18_cpu.zip",body,"smoke.py")


def postcheck():
    proof=read(OUT/"verified.json")
    check(seal()==proof["protocol"],"Changed launch lock")
    for k,h in proof["files"].items():
        check(sha(OUT/k)==h,k)
    observed=read(OUT/"report.json")
    stats={}
    m=Adviser()
    for tag in SEEDS:
        path=OUT/(tag+"_g18.npz")
        check(sha(path)==observed["proof"][tag]["g18"]["digest"],"Candidate array")
        with np.load(path,allow_pickle=False) as f:
            z={k:f[k] for k in ("local","tracks","cmd","active","state","side","offered","route","response","expected","skill")}
        total=0
        for i,side in enumerate(z["side"]):
            m.reset()
            for j,t in enumerate((20,24)):
                if not z["active"][i,t]:
                    break
                h=slice(j*4,j*4+6)
                a=m.query(t,z["local"][i,h],z["tracks"][i,h],z["cmd"][i,t-5:t,0],side,z["state"][i,j])
                if a["skill"] is not None:
                    check(z["skill"][i,t,0]==a["skill"],"Wrong portable option")
                if a["next_tick"] is None:
                    break
            check(m.offered[0]==z["offered"][i] and m.taken[0]==z["route"][i],"Wrong portable timing")
            for k in ("response","expected"):
                check(np.allclose(getattr(m,k)[0],z[k][i],atol=2.e-7,rtol=0.),k)
            total+=1
        stats[tag]=total
        print("Replayed",tag,total,flush=True)
    put(OUT/"portable_checked.json",dict(counts=stats,bundle=sha(OUT/"g18_cpu.zip"),report=sha(OUT/"verified.json")))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        postcheck()
    else:
        bundle()
