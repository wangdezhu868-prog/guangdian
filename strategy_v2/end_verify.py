"""Portable control replay with two clocks, both colors, golden reset and late measurements."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import numpy as np,json
from strategy_v2.end_live import EndLivePolicy
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.end_actions import TIMES,OPTIONS
from strategy_v2.release_live import ReleaseLivePolicy
from strategy_v2.end_alt_live import RidgePolicy
from strategy_v2.g6_live import install

def cases(base,folder):
    args=dict(regular_model=base/"psro_br_2.onnx",golden_model=base/"ppo_generalist.onnx",
              opponent_model=base/"opponent.onnx",adapt_model=base/"adapt.onnx",flow_model=base/"flow.onnx",
              gain_model=base/"gain.onnx",end_models=folder)
    sample=[]
    elapsed=[]
    for team in ("red","white"):
        sign=1 if team=="red" else -1
        for active in (False,True):
            car=EndLivePolicy(team,**args,enable_endgame=active)
            loop=SensorLoop(car)
            packet=dict(units="mm",frame="field",pieces=[dict(x=1500.-sign*240.,y=1030.,team=team,value=3)])
            commands=[]
            def tick(i):
                t=i*.15
                loop.pose(t,(1500.-sign*650.,1000.))
                loop.camera(t,packet)
                loop.radar(t,(1500.+sign*(900.-max(0,i-680)*12.),1050.),(0.,0.))
                return loop.tick(t+.04)
            for i in range(660,744):
                cmd=tick(i)
                if cmd.get("end_window"):commands.append(cmd["end_window"])
            assert commands==car.end_history and len(commands)==2,(commands,cmd)
            for j,rec in enumerate(commands):
                assert abs(rec["t"]-TIMES[j]*.15-.04)<1e-6
                assert rec["executed"]==(rec["recommend"] if active else OPTIONS[j][0])
                assert len(rec["p_win"])==3
            # No advancing a decision on stale data, and no stale state on round reset.
            assert loop.tick(112.10)["action"]=="stop"
            loop.reset(golden=True)
            assert not car.end_history and not car.done
            loop.pose(0.,(1500.,1000.));loop.camera(0.,packet)
            loop.tick(.04)
            loop.reset()
            assert not car.done and car.complete_frames==0
            for i in range(677,684):tick(i)
            assert not car.done
            for j in range(30):
                t=perf_counter()
                car.tree.infer(j%2,np.zeros((1,429),np.float32),car.pred)
                elapsed.append(1000*(perf_counter()-t))
            sample.append(dict(team=team,enabled=active,choices=[k["executed"] for k in commands]))
    alt=RidgePolicy()
    x=np.zeros((1,429),np.float32)
    a=int(alt(0,x)[0]);x[0,418+a]=1.
    b=int(alt(1,x)[0])
    assert a in range(3) and b in range(3)
    car=ReleaseLivePolicy("red",**{k:v for k,v in args.items() if k!="end_models"})
    loop=SensorLoop(car)
    watch=install(car)
    for i in range(660,683):
        t=.15*i
        loop.pose(t,(360.,930.));loop.radar(t,(2300.,1030.),(0.,0.));loop.camera(t,packet)
        cmd=loop.tick(t+.04)
    assert car.checked and cmd["late_exit"]["option"]==-1
    loop.reset(golden=True)
    assert not car.checked and not car.record
    for i in range(55):
        t=.15*i
        loop.pose(t,(1450.-6*i,1050.));loop.camera(t,packet)
        loop.tick(t+.04)
    assert set(watch.history)=={"3.90","5.10","6.00","7.95"},watch.error
    return dict(cases=sample,ridge=[a,b],phase=list(watch.history),
                decision_network_ms=np.percentile(elapsed,[50,95,100]).tolist())

def run():
    root=Path(__file__).resolve().parents[1]
    if (root/"models"/"endplan"/"fit.json").exists():
        return cases(root/"models",root/"models"/"endplan")
    outer=root/"strategy_v2"/"results"
    old=outer/"adapt"/"mini_mec_d54_lab.zip"
    assert sha256(old.read_bytes()).hexdigest()==json.loads(old.with_name("bundle.json").read_text("utf8"))["sha256"]
    with TemporaryDirectory() as tmp,ZipFile(old) as z:
        for k in ("psro_br_2.onnx","ppo_generalist.onnx","adapt.onnx","route.json","opponent.onnx","goal.onnx",
                  "balance.json","gain.onnx","flow.onnx"):
            (Path(tmp)/k).write_bytes(z.read("models/"+k))
        return cases(Path(tmp),outer/"endplan"/"model")

if __name__=="__main__":print(json.dumps(run(),allow_nan=False))
