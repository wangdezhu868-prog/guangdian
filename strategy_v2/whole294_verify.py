"""Replay real simulation observations, exercise stale frames, and time the complete CPU decision."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from time import perf_counter
from collections import Counter
import numpy as np
import json,sys,shutil
from strategy_v2.whole294_live import WholePolicy
from strategy_v2.pulse_data import ROOT,digest,read,join,save
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.watch_live import WatchLivePolicy
from strategy_v2.whole294_stream import sample,replay
OUT=ROOT/"results/whole294"
OLD=ROOT/"results/confirm294"

def subset(d,z,cache,j):
    side=d["side"];policy=z["whole"]
    rng=np.random.default_rng(2815+j)
    r=np.sort(np.concatenate([rng.permutation(np.flatnonzero((side==i)&(policy==k)))[:12]
                              for i in range(2) for k in range(9)]))
    a=policy[r]//3
    data={k:d[k][r] for k in ("board","role","side","first_stage","first_act","first_fresh","tape")}
    data["plan"]=policy[r]
    for k in ("x","tracks","stage","ready"):
        data["mid_"+k]=d["mid_"+k][r,0]
        data[k]=d[k][r,3*a]
    for stage,t in (("mid",r),("late",3*r+a)):
        for col in ("response","shift","displaced","distance"):
            k=stage+"_"+col
            data[k]=cache[k][r]
        for col in ("response","independent","forest","blend"):
            k=stage+"_q_"+col
            data[k]=cache[k][t]
    return data

def bench(d,team,z):
    opts=dict(regular_model=d/"psro_br_2.onnx",golden_model=d/"ppo_generalist.onnx",models=d/"watch",
       end_models=d/"endplan",opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
       gain_model=d/"gain.onnx")
    driver=WholePolicy(team,models_root=d)
    before=WatchLivePolicy(team,mode="observe",**opts)
    loops=[SensorLoop(b) for b in (driver,before)]
    def feed(loop,i):
        t=i*.15
        sign=1 if team=="red" else -1
        loop.pose(t,(1500.-sign*1110.,995.))
        loop.camera(t,dict(units="mm",frame="field",pieces=[dict(x=1500.-sign*1190.,y=920.,team=team,value=3)]))
        loop.radar(t,(1500.+sign*(1000.-(i%50)*12.),1050.),(0.,0.))
        return loop.tick(t+.04)
    for i in range(800):
        x,y=[feed(loop,i) for loop in loops]
        for k in ("action","vx_m_s","vy_m_s","intent"):assert x.get(k)==y.get(k)
    assert not driver.abort and not driver.released and len(driver.reports)==3
    assert all(v["executed"]==0 and v["method"]=="whole" for v in driver.reports)
    recorded=[float(o["t"]) for o in driver.reports]
    rows=np.flatnonzero(z["side"]==int(team=="white"))
    latency=[];counts=Counter()
    def action(j,valid):
        t=perf_counter()
        a,info=driver._point(j,np.array([valid],bool))
        timing.append(1.e3*(perf_counter()-t))
        assert info["recommended"]==a
        if j==0:
            assert (info["prediction"] is not None)==bool(valid)
        elif j==1:
            if valid and z["first_fresh"][r]:
                revision=info["revision_108"]
                assert revision["executed_102"]==int(z["first_act"][r])
                assert abs(sum(revision["prior"])-1.)<1.e-5
                assert 0<=revision["total_variation"]<=1.00001
                if "mid_response" in z:np.testing.assert_allclose(revision["updated"],z["mid_response"][r,0],atol=1.e-4)
            else:assert "revision_108" not in info
        if j and valid and "mid_shift" in z:
            key="mid" if j==1 else "late"
            for idx,opt in enumerate(("clear","deliver")):
                stats=info["prediction"][opt]
                assert abs(stats["change"][1]-z[key+"_shift"][r,idx])<1.e-4
                assert abs(stats["location_difference_ge150_3s"]-z[key+"_displaced"][r,idx])<1.e-4
                assert abs(stats["location_difference_mm_3s"]-z[key+"_distance"][r,idx])<.01
                np.testing.assert_allclose(stats["direction"][1],z[key+"_response"][r,idx+1],atol=1.e-4)
            for method in info["proposals"]:
                np.testing.assert_allclose(info["alternative_advantage"][method],z[key+"_q_"+method][r],atol=1.e-5)
        driver.path[j]=a
        return a
    for r in rows:
        timing=[]
        driver.path=[0,0,0]
        driver.state[0,0]=z["first_stage"][r]
        driver.tape=z["tape"][r:r+1].copy()
        assert action(0,z["first_fresh"][r])==z["first_act"][r]
        for i,(prefix,start) in enumerate((("mid_",0),("",20)),1):
            driver.slots=[(j+start,v[None].copy()) for j,v in enumerate(z[prefix+"x"][r])]
            driver.state[0,0]=z[prefix+"stage"][r]
            driver.regular.belief.tracks[:]=z[prefix+"tracks"][r]
            action(i,z[prefix+"ready"][r])
        got=driver.path[1]*3+driver.path[2]
        assert got==z["plan"][r],(team,r,got,z["plan"][r])
        counts[int(got)]+=1
        latency.append(timing)
    assert len(rows) and len(counts)>=6
    stale,log=driver._point(2,np.array([False]))
    assert stale==0 and log["prediction"] is None
    return dict(team=team,pairs=len(rows),windows=recorded,methods=dict(counts),shadow_equal=800,
                ms_p50_p95_p99=np.percentile(latency,[50,95,99],axis=0).tolist())

def run(src,z):
    return [bench(src,t,z) for t in ("red","white")]


def dropout(d):
    observed={}
    for team in ("red","white"):
        c=WholePolicy(team,models_root=d)
        for key in ("pose","camera","radar"):
            r=replay(c,sample(team,key))
            assert r["missed"]==[105,111] and r["stops"]
            assert all(v[1]==key+"_timeout" for v in r["stops"])
            observed[team+"_"+key]=r["stops"]
    return observed
def exercise(folder,z,smoke):
    report=dict(tests=run(folder,z))
    if not smoke:report["stops"]=dropout(folder)
    return report
def main(smoke=False):
    dest=OLD if smoke else OUT
    p=dest/"local.npz"
    if not p.exists():
        assert not smoke
        audits=[read(OUT/t/"results.json") for t in ("standard","random")]
        aligned=[]
        for tag,a in zip(("standard","random"),audits):
            sample=OUT/tag/"fixture.npz"
            assert a["fixture"]==digest(sample)
            with np.load(sample,allow_pickle=False) as w:aligned.append(dict(w))
        np.savez_compressed(p,**join(aligned))
    if (dest/"cpu.json").exists():assert digest(p)==read(dest/"cpu.json")["samples"]
    with np.load(p,allow_pickle=False) as w:z=dict(w)
    folder=ROOT.parent/"models"
    if (folder/"whole294/forecast.onnx").exists():report=exercise(folder,z,smoke)
    else:
        prev=OLD/"mini294_verified.zip"
        assert read(OLD/"bundle.json")["sha256"]==digest(prev)
        with TemporaryDirectory() as tmp,ZipFile(prev) as h:
            for k in h.namelist():
                if k.startswith("models/") and k.endswith((".json",".onnx",".npz")):h.extract(k,tmp)
            d=Path(tmp)/"models"
            target=d/"whole294";target.mkdir()
            for name in ("forecast.onnx","forecast.json","trees.json","response_mid.npz","response_late.npz"):
                shutil.copyfile(OUT/"model"/name,target/name)
            report=exercise(d,z,smoke)
    report.update(source=digest(Path(__file__)),samples=digest(p),script=digest(ROOT/"whole294_live.py"))
    if not smoke and not (OUT/"cpu.json").exists():save(OUT/"cpu.json",report)
    print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--smoke"])
    main(bool(sys.argv[1:]))
