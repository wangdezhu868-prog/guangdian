"""Independent shadow integration test. Requires model weights, NumPy, onnxruntime; never connects to the robot."""
from pathlib import Path
import json
import numpy as np
from time import perf_counter
from strategy_v2.pilot294 import Pilot,preview,models,sample,run
from strategy_v2.anticipate294 import OUT,forecast,predict,ROOT,report
from strategy_v2.pulse_data import digest,read,save
from strategy_v2.fuse294_live import Observer,observe

def capture():
    src=ROOT/"results/early294"
    assert digest(src/"data.npz")==read(src/"manifest.json")["sha"]
    with np.load(src/"data.npz") as f:
        b=f["board"];stage=f["tick"]
        ok=f["valid"].all(1)&np.isin(b,read(OUT/"plan.json")["held"])&(f["role"]<8)
        idx=np.flatnonzero(ok)
        x=f["x"][idx];mem=f["plan"][idx]
    assert len(x)>0 and set(stage[idx])=={240,400,600}
    c=predict(x,mem)
    path=OUT/"shadow.npz"
    if path.exists():raise FileExistsError(path)
    np.savez_compressed(path,x=x,plan=mem,answer=c,stage=stage[idx])
    return path
def fixture(path):
    with np.load(path,allow_pickle=False) as f:d=dict(f)
    x=d["x"];p=d["plan"]
    assert np.array_equal(predict(x,p),d["answer"])
    ms=[];ex=[]
    for i in range(len(x)):
        t=perf_counter()
        r=preview(x[i:i+1],p[i:i+1])
        ms.append(1.e3*(perf_counter()-t))
        assert not r["executed"] and r["recommended"]==d["answer"][i]
        if i%48==0:
            assert report(x[i:i+1],p[i:i+1])["recommended"]==r["recommended"]
            ex.append(r)
    bad=x[:1].copy();bad[0,-1,6]=0.
    assert preview(bad,p[:1])["status"]=="stale"
    bad[0,1,20]=bad[0,0,20]
    try:preview(bad,p[:1])
    except ValueError:pass
    else:raise ValueError("tape gap ignored")
    return dict(raw=digest(path),count=len(ms),examples=len(ex),
        generated=np.bincount(d["answer"],minlength=5).tolist(),ms_p50_p95_p99=np.percentile(ms,[50,95,99]).tolist())

def validate():
    refs=OUT/"examples.npz"
    assert digest(refs)==read(OUT/"model.json")["example"]
    with np.load(refs) as f:
        z=forecast(f["x"],f["plan"])
        err=max(float(np.max(abs(f[k]-v))) for k,v in z.items())
        assert err<.0003
    path=OUT/"shadow.npz"
    if not path.exists():capture()
    if (OUT/"pilot.json").exists():assert read(OUT/"pilot.json")["pairs"]["raw"]==digest(path)
    proofs=dict(pairs=fixture(path),error=err,source=digest(Path(__file__)),streams={})
    with models() as d:
        for team in ("red","white"):
            c=Pilot(team,models_root=d)
            frozen=Observer(team,models_root=d)
            both=[]
            for miss in (None,"camera","radar","pose"):
                r=run(c,sample(team,miss))
                z=observe(frozen,sample(team,miss))
                assert all(r[k]==z[k] for k in ("windows","last","stops","missed"))
                assert len(r["early"])==3 and not r["early_missing"]
                assert all(v["status"]=="ok" and v["executed"]==0 for v in r["early"])
                if miss:
                    assert r["stops"] and r["missed"]==[105,111]
                else:assert not r["stops"] and not r["missed"] and len(r["route_forecasts"])==161
                both.append(dict(mode=miss or "clean",times=[e["time_s"] for e in r["early"]],stops=r["stops"]))
            proofs["streams"][team]=both
    if not (OUT/"pilot.json").exists():save(OUT/"pilot.json",proofs)
    print(json.dumps(proofs))
if __name__=="__main__":validate()
