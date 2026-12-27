"""Isolated offline command replay and inference checks with no simulation imports."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import numpy as np
from strategy_v2.watch_live import Watch,WatchLivePolicy
from strategy_v2.adapt_live import AdaptivePolicy
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.watch_rule import recommendations
from strategy_v2.g7_watch import install

def run_case(base,models,second):
    args=dict(regular_model=base/"psro_br_2.onnx",golden_model=base/"ppo_generalist.onnx",
              opponent_model=base/"opponent.onnx",adapt_model=base/"adapt.onnx",flow_model=base/"flow.onnx",
              gain_model=base/"gain.onnx")
    summary=[]
    for team in ("red","white"):
        sign=1 if team=="red" else -1
        baseline=AdaptivePolicy(team,**args,profile="read")
        observer=WatchLivePolicy(team,**args,models=models,end_models=second,effect=models.parent/"effect")
        gold=install(observer)
        pair=[SensorLoop(p) for p in (baseline,observer)]
        packet=dict(units="mm",frame="field",pieces=[dict(x=1500.-sign*1190.,y=920.,team=team,value=3)])
        def step(loop,i):
            t=i*.15
            loop.pose(t,(1500.-sign*1110.,995.))
            loop.camera(t,packet)
            loop.radar(t,(1500.+sign*(1000.-(i%50)*12.),1050.),(0.,0.))
            return loop.tick(t+.04)
        for i in range(746):
            before,after=[step(loop,i) for loop in pair]
            for field in ("action","vx_m_s","vy_m_s","skill","stage","intent"):
                assert before.get(field)==after.get(field),(team,i,field)
        assert observer.filled==171 and len(observer.reports)==1
        report=observer.reports[0]
        assert abs(report["t"]-102.04)<1e-6 and report["executed"]=="read"
        assert np.allclose(observer.tape[0,:,20],np.arange(171)*.6/120,atol=.0005)
        assert np.isclose(sum(report["behind_tie_ahead"]),1.)
        for arm in report["effect"].values():
            for task in arm.values():
                assert np.allclose(np.array(task["if_read"])-task["read_only"],task["both"])
                assert np.allclose(np.array(task["if_action"])-task["action_only"],task["both"])
        summary.append(dict(team=team,ticks=746,observations=observer.filled,mode=observer.watch_mode))
        assert pair[1].tick(113.0)["action"]=="stop"
        pair[1].reset(golden=True)
        assert observer.filled==0 and observer.reports==[] and not observer.executed
        pair[0].reset(golden=True)
        for j in range(46):
            t=j*.15
            line=[]
            for loop in pair:
                loop.pose(t,(1450.+j*2.,980.));loop.camera(t,packet,opponent_xy=(1700.,1100.))
                cmd=loop.tick(t+.04)
                line.append(tuple(cmd.get(k) for k in ("action","skill","vx_m_s","vy_m_s")))
            assert line[0]==line[1]
        assert gold.last is not None and not gold.error,gold.error
        summary[-1].update(gold_ticks=46,recorded=True)
        pair[1].reset()
        for i in range(663,686):step(pair[1],i)
        assert observer.filled==0 and not observer.reports
    endpoint=Watch(models)
    fixture=Path(models)/"sample.npz"
    with np.load(fixture,allow_pickle=False) as f:
        y=endpoint.predict(f["x"])
        keys=["status","branch","motion","turn","risk"]
        err=max(float(np.max(abs(o-f[k]))) for o,k in zip(y,keys))
        assert err<1.e-4,err
        first,second_plan=recommendations(np,f["eligible"],f["phase"],f["fresh"],f["x"],y[0],y[1],y[3],y[4])
        assert np.array_equal(first,f["veto"]) and np.array_equal(second_plan,f["swing"])
        x=f["x"][:1].copy()
        mask_counts={k:int(f[k].astype(bool).sum()) for k in ["eligible","veto","swing"]}
    lat=[]
    for i in range(132):
        then=perf_counter()
        endpoint.predict(x)
        if i>=4:lat.append((perf_counter()-then)*1000.)
    for bad in (x[:,:170],x.astype(np.float64),np.full_like(x,np.nan)):
        try:endpoint.predict(bad)
        except ValueError:continue
        raise AssertionError("invalid data accepted")
    return dict(cases=summary,fixture_actions=mask_counts,probability_error=err,
                latency_ms_p50_p95=np.percentile(lat,[50,95]).tolist())

def run():
    root=Path(__file__).resolve().parents[1]
    base=root/"models"
    if (base/"watch").exists():return run_case(base,base/"watch",base/"endplan")
    results=root/"strategy_v2"/"results"
    old=results/"endplan"/"mini_endgame_lab.zip"
    assert sha256(old.read_bytes()).hexdigest()==json.loads(old.with_name("bundle.json").read_text("utf8"))["sha256"]
    with TemporaryDirectory() as tmp,ZipFile(old) as z:
        for k in ("psro_br_2.onnx","ppo_generalist.onnx","adapt.onnx","route.json","opponent.onnx","goal.onnx",
                  "balance.json","gain.onnx","flow.onnx"):
            (Path(tmp)/k).write_bytes(z.read("models/"+k))
        return run_case(Path(tmp),results/"watch"/"model",results/"endplan"/"model")
if __name__=="__main__":print(json.dumps(run(),allow_nan=False))
