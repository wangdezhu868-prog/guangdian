"""CPU-only decision parity check using frozen local inputs. No robot interface."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
from collections import Counter
import json,sys
import numpy as np
from strategy_v2.confirm294_live import TurningObserver
from strategy_v2.pulse_data import read,digest,ROOT
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.watch_live import WatchLivePolicy
OUT=ROOT/"results/confirm294"

def fixture(smoke=False):
    src=ROOT/"results/reserve" if smoke else OUT
    report=read(src/"report.json")
    tables=[]
    for j,name in enumerate(("fixed","noise")):
        path=src/name
        assert report[name]["proof"]["sample"]==digest(path/"data.npz")
        if smoke:
            assert digest(src/"back_paths.npz")==read(src/"backward.json")["actions"]
            with np.load(src/"back_paths.npz",allow_pickle=False) as p:
                policy=np.split(p["greedy"],2)[j]
        else:
            assert digest(path/"decisions.npz")==report[name]["decisions"]
            with np.load(path/"decisions.npz",allow_pickle=False) as p:policy=p["greedy"]
        with np.load(path/"data.npz",allow_pickle=False) as s:
            # Replay a deterministic stratified sample of action pairs and sides, no outcome filtering.
            side=s["side"]
            rng=np.random.default_rng(904+j)
            groups=[rng.permutation(np.flatnonzero((side==i)&(policy==k)))[:12] for i in range(2) for k in range(9)]
            r=np.sort(np.concatenate(groups))
            a=policy[r]//3
            p={k:s[k][r] for k in ("side","tape","first_act","first_stage","first_fresh")}
            p["plan"]=policy[r]
            for key in ("x","tracks","stage","ready"):
                p["mid_"+key]=s["mid_"+key][r,0]
                p[key]=s[key][r,3*a]
            assert digest(path/"decisions.npz")==report[name]["decisions"]
            with np.load(path/"decisions.npz",allow_pickle=False) as h:
                for k,row in (("mid",r),("late",3*r+a)):
                    p[k+"_net"]=h[k+"_change"][row,1:,1]
                    p[k+"_tree"]=h[k+"_tree"][row,15:17]
            tables.append(p)
    return {k:np.concatenate([s[k] for s in tables]) for k in tables[0]}

def bench(d,team,z):
    opts=dict(regular_model=d/"psro_br_2.onnx",golden_model=d/"ppo_generalist.onnx",models=d/"watch",
       end_models=d/"endplan",opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
       gain_model=d/"gain.onnx")
    driver=TurningObserver(team,reserve=d/"reserve",pulse=d/"pulse",**opts)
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
    assert all(v["executed"]==0 and v["method"]=="greedy" for v in driver.reports)
    recorded=[float(o["t"]) for o in driver.reports]
    rows=np.flatnonzero(z["side"]==int(team=="white"))
    latency=[];counts=Counter()
    def action(j,valid):
        t=perf_counter()
        a,info=driver._point(j,np.array([valid],bool))
        timing.append(1.e3*(perf_counter()-t))
        assert info["recommended"]==a
        if j and valid:
            key="mid" if j==1 else "late"
            for idx,opt in enumerate(("clear","deliver")):
                dist=info["turn_3s"][opt]
                assert 0<=dist["calibrated"]<=1
                assert abs(dist["tree"]-z[key+"_tree"][r,idx])<1.e-7
                assert abs(dist["gru"]-z[key+"_net"][r,idx])<1.e-4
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
    assert stale==0 and log["turn_3s"] is None
    return dict(team=team,pairs=len(rows),windows=recorded,methods=dict(counts),shadow_equal=800,
                ms_p50_p95_p99=np.percentile(latency,[50,95,99],axis=0).tolist())

def run(src,z):
    return [bench(src,t,z) for t in ("red","white")]

def main():
    assert sys.argv[1:] in ([],["--smoke"])
    smoke=bool(sys.argv[1:])
    if not smoke and (OUT/"local.npz").exists():
        assert digest(OUT/"local.npz")==read(OUT/"cpu.json")["samples"]
        with np.load(OUT/"local.npz",allow_pickle=False) as f:z=dict(f)
    else:z=fixture(smoke)
    local=ROOT.parent/"models"
    if (local/"reserve/back_greedy.npz").exists():
        tests=run(local,z)
    else:
        old=ROOT/"results/reserve/mini_reserve_lab.zip"
        assert digest(old)==read(old.with_name("bundle.json"))["sha256"]
        with TemporaryDirectory() as tmp,ZipFile(old) as archive:
            for k in archive.namelist():
                if k.startswith("models/") and k.endswith((".json",".onnx",".npz")):archive.extract(k,tmp)
            tests=run(Path(tmp)/"models",z)
    if not smoke and not (OUT/"local.npz").exists():
        np.savez_compressed(OUT/"local.npz",**z)
        (OUT/"cpu.json").write_text(json.dumps(dict(samples=digest(OUT/"local.npz"),tests=tests,source=digest(Path(__file__))),indent=2),"utf8")
    print(json.dumps(tests))
if __name__=="__main__":main()
