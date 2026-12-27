"""Check CPU outputs, decision windows and transparent shadow operation from any checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from time import perf_counter
import json
import numpy as np
from strategy_v2.pulse_live import Pulse,PulsePolicy,WatchLivePolicy
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.pulse_update import UpdatePolicy
from strategy_v2.pulse_data import read,digest,ROOT,MODEL

def test_model(r):
    net=Pulse(r)
    a=read(r/"main.json")
    path=r/"sample.npz"
    assert a["sample"]==digest(path)
    out={}
    with np.load(path,allow_pickle=False) as f:
        for j in (131,171):
            x=f["x"][:,:j]
            y,tree=net.forecast(x)
            err=max(float(abs(z-f[k+str(j)]).max()) for k,z in zip(("state","paired","behavior","shift","route","contact","uncertainty"),y))
            assert err<.001 and ((tree is None)==(j==131))
            lat=[]
            for i in range(128):
                t=perf_counter()
                item=net.decision(x[i%64:i%64+1],8,True)
                if i>=8:lat.append(1000*(perf_counter()-t))
                assert ("direction" in item)==(j==171)
            for stage,ok in [(8,False),(3,True)]:
                assert not any(net.decision(x[:1],stage,ok)["proposals"].values())
            out[str(j)]=dict(max_error=err,p50_95_99_ms=np.percentile(lat,[50,95,99]).tolist())
        for bad in (x[:,:132],x.astype(float),np.full_like(x,np.nan)):
            try:net.forecast(bad)
            except ValueError:continue
            raise RuntimeError("bad history")
    return out
def loop(d,r,team):
    opts=dict(regular_model=d/"psro_br_2.onnx",golden_model=d/"ppo_generalist.onnx",models=d/"watch",
       end_models=d/"endplan",opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
       gain_model=d/"gain.onnx")
    ref=WatchLivePolicy(team,mode="observe",**opts)
    new=PulsePolicy(team,pulse=r,**opts)
    test=UpdatePolicy(team,pulse=r,strategy="pulse",**opts)
    # Interface test only. Force a 102 s option to exercise the update in both colors.
    run=test.pulse.decision
    def force(x,phase,ok):
        z=run(x,phase,ok)
        if x.shape[1]==171:z["proposals"]["pulse"]=1 if team=="red" else 2
        return z
    test.pulse.decision=force
    loops=[SensorLoop(b) for b in (ref,new,test)]
    def frame(h,i):
        t=i*.15
        sign=1 if team=="red" else -1
        h.pose(t,(1500.-sign*1110.,995.))
        h.camera(t,dict(units="mm",frame="field",pieces=[dict(x=1500.-sign*1190.,y=920.,team=team,value=3)]))
        h.radar(t,(1500.+sign*(1000.-(i%50)*12.),1050.),(0.,0.))
        return h.tick(t+.04)
    for i in range(800):
        a,b,c=[frame(h,i) for h in loops]
        for key in ("action","vx_m_s","vy_m_s","intent","skill","stage"):
            assert a.get(key)==b.get(key),(team,key,i)
        assert np.isfinite([c["vx_m_s"],c["vy_m_s"]]).all()
    for z in (new,test):
        assert z.filled==171 and len(z.reports)==2 and not any("error" in v for v in z.reports)
        assert np.allclose([v["t"] for v in z.reports],[78,102],atol=.1)
    assert not new.released and not new.executed
    assert test.updated and abs(test.updated["observed_s"]-103.24)<.0001 and test.updated["target_s"]==105.
    assert abs(sum(test.updated["direction"])-1.)<1.e-5 and test.pending is None
    result=dict(side=team,frames=800,forced_test_update=test.updated,windows=[v["t"] for v in new.reports])
    for h in loops:h.reset(golden=True)
    for i in range(50):
        a,b,c=[frame(h,i) for h in loops]
        for k in ("action","vx_m_s","vy_m_s"):assert a.get(k)==b.get(k)==c.get(k)
    assert not test.reports and not test.released and not new.reports and not test.updated
    loops[-1].reset()
    for i in range(671,700):frame(loops[-1],i)
    assert not test.reports and loops[-1].tick(106.)["action"]=="stop"
    return result
def run():
    def check(d,r):
        return dict(model=test_model(r),loop=[loop(d,r,t) for t in ("red","white")])
    d=ROOT.parent/"models"
    if (d/"pulse"/"pulse.onnx").exists():return check(d,d/"pulse")
    old=ROOT/"results/lanes/mini_lanes_lab.zip"
    assert digest(old)==read(old.with_name("bundle.json"))["sha256"]
    with TemporaryDirectory() as tmp,ZipFile(old) as z:
        for k in z.namelist():
            if k.startswith("models/") and k.endswith((".json",".onnx")):z.extract(k,tmp)
        return check(Path(tmp)/"models",MODEL)
if __name__=="__main__":print(json.dumps(run(),allow_nan=False))
