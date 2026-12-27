"""Verify the three early suggestions independently on every CART path."""
from strategy_v2.finish294_car import Router,TIMES,align,OUT,read,sha
import numpy as np
import sys,json
def put(path,data):path.write_text(json.dumps(data,indent=2),encoding='utf8')
def run(full):
    root=OUT/"deployment"
    if full:
        examples={};lat=[];counts=np.zeros(3,int);n=0
        for tag in ("fixed","noise"):
            with np.load(root/tag/"play.npz") as z:
                x=z["x"][:,1];p=z["plan"][:,1];a=z["action"][:,1,:3]
                health=z["valid"][:,1]
            for i in np.flatnonzero(health):
                s=Router()
                for j,t in enumerate(TIMES):
                    r=s.query(t,x[i,j],p[i,j])
                    assert r["recommended"]==a[i,j] and not r["executed"],(tag,i,t,r["recommended"],a[i,j])
                    lat.append(r["ms"])
                k=s.choice
                counts[k]+=1
                n+=1
                examples.setdefault((k,tuple(a[i])),dict(x=x[i],p=p[i],a=a[i],c=k))
        rows=list(examples.values())
        assert counts.min()>0
        dest=OUT/"car_samples.npz"
        if not dest.exists():np.savez_compressed(dest,**{k:np.stack([d[k] for d in rows]) for k in rows[0]})
        record=dict(valid=n,calls=len(lat),controllers=counts.tolist(),ms=np.percentile(lat,[50,95,99]).tolist(),
                 samples=len(rows),file=sha(dest),source=sha(OUT.parents[1]/"finish294_car.py"))
        if not (OUT/"car.json").exists():put(OUT/"car.json",record)
        print(record)
    record=read(OUT/"car.json")
    assert record["file"]==sha(OUT/"car_samples.npz") and record["source"]==sha(OUT.parents[1]/"finish294_car.py")
    with np.load(OUT/"car_samples.npz") as z:
        for x,p,a,c in zip(z["x"],z["p"],z["a"],z["c"]):
            s=Router()
            for j,t in enumerate(TIMES):
                r=s.query(t,x[j],p[j])
                assert r["recommended"]==a[j] and r["controller_id"]==c and not r["executed"]
    for k in ("late","early","order","repeat","nan","stale"):
        s=Router()
        u=x[0].copy()
        if k=="stale":
            u[-1,6]=0
            assert s.query(36,u,p[0])["controller_id"]==0
            continue
        if k=="late":u[-1,20]+=.16/120.
        if k=="early":u[0,20]-=.02/120.
        if k=="repeat":s.query(36,u,p[0])
        if k=="nan":u[5,0]=np.nan
        try:
            u,actual=align(u,36)
            s.query(60 if k=="order" else 36,u,p[0])
        except ValueError:continue
        raise AssertionError(k)
    print("verified",record["samples"],"CART cases and 6 controls")
if __name__=="__main__":run("--capture" in sys.argv)
