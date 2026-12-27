"""Exercise packaged ONNX on prior fixtures, SensorLoop and a simulated clock. No devices."""
import json
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
from strategy_v2.lanes_live import Lanes,LanePolicy,to_mm
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.lanes_log import recorded_tick
from strategy_v2.watch_live import WatchLivePolicy

def check_models(root):
    m=Lanes(root)
    rec=json.loads((root/"manifest.json").read_text("utf8"))
    data=root/"fixtures.npz"
    assert sha256(data.read_bytes()).hexdigest()==rec["fixture"]
    with np.load(data,allow_pickle=False) as z:
        y=m.predict(z["x"])
        error=[float(np.max(np.abs(v-z[k]))) for v,k in zip(y,("style","weight","paths","command","change","alert"))]
        assert max(error)<.001
        assert np.allclose(m.profile(z["x"]),y[0],atol=1.e-5)
        x=z["x"][:1]
        for invalid in (x[:,:170],np.zeros((1,171,57),np.float32),x.astype(np.float64),np.full_like(x,np.nan)):
            try:m.predict(invalid)
            except ValueError:continue
            raise RuntimeError("corrupt history accepted")
        lat=[]
        for i in range(124):
            t=perf_counter()
            m.predict(x)
            if i>=4:lat.append(1.e3*(perf_counter()-t))
        return dict(max_delta=error,rows=len(z["x"]),latency_ms=np.percentile(lat,[50,95,99]).tolist())
def check_loop(root,models):
    opts=dict(regular_model=models/"psro_br_2.onnx",golden_model=models/"ppo_generalist.onnx",models=models/"watch",
       end_models=models/"endplan",opponent_model=models/"opponent.onnx",adapt_model=models/"adapt.onnx",flow_model=models/"flow.onnx",
       gain_model=models/"gain.onnx")
    cases=[]
    for team in ("red","white"):
        sign=1 if team=="red" else -1
        reference=WatchLivePolicy(team,mode="observe",**opts)
        new=LanePolicy(team,lanes=root,**opts)
        test=LanePolicy(team,lanes=root,lane_mode="guided",**opts)
        loops=[SensorLoop(b) for b in (reference,new,test)]
        packet=dict(units="mm",frame="field",pieces=[dict(x=1500.-sign*1190.,y=920.,team=team,value=3)])
        def frame(loop,i):
            t=i*.15
            loop.pose(t,(1500.-sign*1110.,995.))
            loop.camera(t,packet)
            loop.radar(t,(1500.+sign*(1000.-(i%50)*12.),1050.),(0.,0.))
            if loop is loops[1]:
                class Tap:
                    def forecast(self,anchor_ns,ready_ns,positions_mm):
                        assert ready_ns>anchor_ns
                        log.append((anchor_ns,positions_mm))
                aa=i*150000000+40000000
                return recorded_tick(loop,Tap(),epoch_ns=0,clock_ns=iter([aa,aa+4150000]).__next__)
            return loop.tick(t+.04)
        log=[]
        for i in range(800):
            a,b,c=[frame(x,i) for x in loops]
            for key in ("action","vx_m_s","vy_m_s","intent","skill","stage"):
                assert a.get(key)==b.get(key),(team,key,i)
            assert np.isfinite([c["vx_m_s"],c["vy_m_s"]]).all()
            if i<680:assert new.forecast_mm() is None
            if i==680:
                pred=new.forecast_mm()
                assert set(pred)=={1.2,3.0}
                assert test.forecast_mm() is not None
        assert new.forecast_mm()==pred
        assert len(log)==171 and log[-1][1]==pred and log[-1][0]==102040000000
        assert set(log[0][1])=={.6,1.2,3.}
        for b in [new,test]:
            assert not b.lane_error and len(b.route_log)==2 and len(b.profiles)==5
            assert not b.scout_failed and len(b.trace)==b.scout.steps==171
            assert all(abs(sum(z.values())-1.)<.0001 for z in b.profiles.values())
        assert test.checked and not any(v["active"] for v in new.route_log)
        cases.append(dict(team=team,regular=800,style_samples=len(new.profiles),route_views=len(new.route_log),
                    golden=46,original_mm=pred,logged=len(log)))
        for loop in loops:assert loop.tick(120.)["action"]=="stop"
        for loop in loops:loop.reset(golden=True)
        assert not new.trace and not test.trace and not new.profiles and not test.route_log and test.forecast_mm() is None
        for j in range(46):
            t=j*.15
            line=[]
            for loop in loops:
                loop.pose(t,(1450.+j*2.,980.));loop.camera(t,packet,opponent_xy=(1700.,1100.))
                cmd=loop.tick(t+.04)
                line.append(tuple(cmd.get(k) for k in ("action","skill","vx_m_s","vy_m_s")))
            assert line[0]==line[1]==line[2]
        loop=loops[2]
        loop.reset()
        for i in range(661,693):frame(loop,i)
        assert not test.profiles and test.forecast_mm() is None
        assert loop.tick(105.6)["action"]=="stop"
        frame(loop,705)
        assert not test.profiles and test.forecast_mm() is None
    return cases

def run():
    project=Path(__file__).resolve().parents[1]
    def verify(d,r):
        return dict(network=check_models(r),loop=check_loop(r,d))
    if (project/"models/lanes/lanes.onnx").exists():return verify(project/"models",project/"models/lanes")
    folder=project/"strategy_v2"/"results"
    old=folder/"watch"/"mini_watch_lab.zip"
    assert sha256(old.read_bytes()).hexdigest()==json.loads(old.with_name("bundle.json").read_text())["sha256"]
    with TemporaryDirectory() as tmp,ZipFile(old) as z:
        for k in z.namelist():
            if k.startswith("models/") and k.endswith((".json",".onnx")):z.extract(k,tmp)
        return verify(Path(tmp)/"models",folder/"lanes"/"model")
if __name__=="__main__":print(json.dumps(run(),allow_nan=False))
