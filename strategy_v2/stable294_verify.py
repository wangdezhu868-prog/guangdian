"""Validate the portable controller, full and blind ONNX files, and the isolated CPU stream."""
import sys,shutil,json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from collections import Counter
from time import perf_counter
import numpy as np
from strategy_v2.stable294_live import StablePolicy
from strategy_v2.stable294_policy import IN,OUTPUT,session,diagnose
from strategy_v2.stable294_data import OUT,MODEL,digest,read,save,ROOT
PREV=ROOT/'results/reply294'
from strategy_v2.whole294_stream import sample,replay
from strategy_v2.watch_live import WatchLivePolicy
from strategy_v2.flow_stream import SensorLoop
def bench(d,team,z):
    opts=dict(regular_model=d/"psro_br_2.onnx",golden_model=d/"ppo_generalist.onnx",models=d/"watch",
       end_models=d/"endplan",opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
       gain_model=d/"gain.onnx")
    driver=StablePolicy(team,models_root=d)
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
    assert all(v["executed"]==0 for v in driver.reports)
    recorded=[float(o["t"]) for o in driver.reports]
    rows=np.flatnonzero(z["side"]==int(team=="white"))
    latency=[];counts=Counter()
    def action(j,valid):
        t=perf_counter()
        a,info=driver._point(j,np.array([valid],bool))
        timing.append(1.e3*(perf_counter()-t))
        assert info["recommended"]==a
        if j and valid:
            k="mid_" if j==1 else "late_"
            assert 0<=info["frozen"]<3
            np.testing.assert_allclose(info["q"],z[k+"q"][r],atol=.00002)
            np.testing.assert_allclose(info["expected_opponent_xy_m"],z[k+"prior"][r,:2],atol=.00002)
            np.testing.assert_allclose(info["prior_direction"],z[k+"intent"][r],atol=.00002)
            assert info["actual_history"]==driver.path[:j]
            for name in ("continue","clear","deliver"):
                forecast=info["prediction"][name]
                assert np.array(forecast["flow_points"]).shape==((3,4) if j==1 else (4,))
                np.testing.assert_allclose(np.sum(forecast["direction"],-1),1.,atol=1.e-5)
                assert all(0.<=v<=1. for v in forecast["p_change"])
            if j==1:assert info["tentative_111"]==z["opening"][r]
            elif z["mid_ready"][r]:assert info["same_path"] and info["prior_plan"]==z["opening"][r]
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
        assert got==z["path"][r],(team,r,got,z["path"][r])
        counts[int(got)]+=1
        latency.append(timing)
    assert len(rows) and len(counts)>=(6 if len(z["side"])>100 else 1)
    stale,log=driver._point(2,np.array([False]))
    assert stale==0 and log["reason"]=="stale"
    return dict(team=team,pairs=len(rows),windows=recorded,methods=dict(counts),shadow_equal=800,
                ms_p50_p95_p99=np.percentile(latency,[50,95,99],axis=0).tolist())

def run(src,z):
    return [bench(src,t,z) for t in ("red","white")]


def dropout(d):
    observed={}
    for team in ("red","white"):
        c=StablePolicy(team,models_root=d)
        for key in ("pose","camera","radar"):
            r=replay(c,sample(team,key))
            assert r["missed"]==[105,111] and r["stops"]
            assert all(v[1]==key+"_timeout" for v in r["stops"])
            observed[team+"_"+key]=r["stops"]
    return observed
def network_checks():
    tests={}
    for k in ("history","short"):
        meta=read(MODEL/(k+".json"))
        trial=session(MODEL,k+".onnx",meta,"onnx")
        p=MODEL/(k+"_test.npz")
        assert digest(p)==meta["sample"]
        with np.load(p,allow_pickle=False) as f:sample=dict(f)
        d={a:sample[a] for a in IN}
        def check(z):
            ans=dict(zip(OUTPUT,trial.run(OUTPUT,z)))
            diagnose(ans)
            return ans
        y=check(d)
        err=max(float(abs(y[a]-sample[a]).max()) for a in OUTPUT)
        assert err<.0003
        # The prior estimates only the earlier action using the information that existed then.
        swapped=d["h"].copy()
        swapped[:,:10]=swapped[::-1,:10]
        recent=check(dict(d,x=d["x"][::-1].copy(),p=d["p"][::-1].copy(),h=swapped))
        assert np.array_equal(y["prior"],recent["prior"])
        assert np.array_equal(y["intent"],recent["intent"])
        earlier=check(dict(d,long=d["long"][::-1].copy()))
        response=float(abs(y["reward"]-earlier["reward"]).max())
        assert response==0. if k=="short" else response>.000001
        tests[k]=dict(error=err,prior_unchanged=True,history_change=response)
    return tests
def verify(folder,z):
    return dict(tests=run(folder,z),stops=dropout(folder),networks=network_checks())
def main():
    dev=sys.argv[1:]==["--development"]
    p=OUT/("development.npz" if dev else "sample.npz")
    if not dev:assert read(OUT/"report.json")["sample"]==digest(p)
    with np.load(p,allow_pickle=False) as f:z=dict(f)
    folder=ROOT.parent/"models"
    if (folder/"stable294/history.onnx").exists():
        report=verify(folder,z)
    else:
        bundle=PREV/"mini294_response_lab.zip"
        assert read(PREV/"bundle.json")["sha256"]==digest(bundle)
        with TemporaryDirectory() as tmp,ZipFile(bundle) as h:
            for k in h.namelist():
                if k.startswith("models/") and k.endswith((".onnx",".npz",".json")):h.extract(k,tmp)
            folder=Path(tmp)/"models"
            target=folder/"stable294";target.mkdir()
            for f in ("history.onnx","history.json"):shutil.copyfile(MODEL/f,target/f)
            report=verify(folder,z)
    report.update(samples=digest(p),code=digest(Path(__file__)),controller=digest(ROOT/"stable294_live.py"))
    if not dev and not (OUT/"cpu.json").exists():save(OUT/"cpu.json",report)
    print(json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
