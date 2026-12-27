"""CPU-only parity on ONNX fixtures, both teams, stop/restart, observed choice timing."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from time import perf_counter
import json
import numpy as np
from strategy_v2.relay_rules import LABELS,prior,align
from strategy_v2.relay_live import RelayPolicy,Reaction
from strategy_v2.pulse_data import read,digest,ROOT
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.watch_live import WatchLivePolicy
def model_check(folder):
    q=Reaction(folder)
    f=folder/"fixture.npz"
    assert digest(f)==read(folder/"trained.json")["fixture"]
    result={}
    with np.load(f,allow_pickle=False) as z:
        x=z["x"]
        p=q.infer(x)
        err=max(float(abs(z[k]-y).max()) for k,y in zip(LABELS,p))
        assert err<.0005
        for n in (1,5,11):
            prefix=q.infer(x[:,:n])[0]
            assert np.allclose(prefix,z["pair"][:,:n],atol=.0005)
            lat=[]
            for j in range(208):
                i=j%len(x)
                start=perf_counter()
                item=q.update(x[i:i+1,:n])
                lat.append((perf_counter()-start)*1.e3)
                assert ("next" in item)==(n==11)
            result[str(n)]=np.percentile(lat[8:],[50,95,99]).tolist()
        for bad in (x[:,:0],x.astype(float),x[:,:,:137],np.full_like(x,np.nan)):
            try:q.infer(bad)
            except ValueError:continue
            raise RuntimeError("bad tape accepted")
    return dict(n=len(x),cuda_onnx_max=err,p50_95_99=result)
def bench(d,r,team):
    opts=dict(regular_model=d/"psro_br_2.onnx",golden_model=d/"ppo_generalist.onnx",models=d/"watch",
       end_models=d/"endplan",opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
       gain_model=d/"gain.onnx")
    ref=WatchLivePolicy(team,mode="observe",**opts)
    new=RelayPolicy(team,relay=r,pulse=d/"pulse",**opts)
    test=RelayPolicy(team,relay=r,pulse=d/"pulse",mode="relay",**opts)
    # Force the two paths only here to test the branch path even on synthetic input.
    a=1 if team=="red" else 2
    def force():
        p,t=test.pulse.forecast(test.tape)
        return a,dict(old=0,suggested=a),prior(p,t,np.array([a]))
    test._entry=force
    update=test.reaction.update
    def second(x):
        v=update(x)
        if x.shape[1]==11:v["next"]=3-a
        return v
    test.reaction.update=second
    loops=[SensorLoop(b) for b in (ref,new,test)]
    def frame(h,i):
        t=i*.15
        sign=1 if team=="red" else -1
        h.pose(t,(1500.-sign*1110.,995.))
        h.camera(t,dict(units="mm",frame="field",pieces=[dict(x=1500.-sign*1190.,y=920.,team=team,value=3)]))
        h.radar(t,(1500.+sign*(1000.-(i%50)*12.),1050.),(0.,0.))
        return h.tick(t+.04)
    for i in range(800):
        x,y,z=[frame(h,i) for h in loops]
        for key in ("action","vx_m_s","vy_m_s","intent","skill","stage"):
            assert x.get(key)==y.get(key),(team,key,i)
        assert np.isfinite([z["vx_m_s"],z["vy_m_s"]]).all()
    assert not new.released and not new.updates and len(new.reports)==1
    assert test.released and not test.failed and len(test.updates)==11
    assert [v["executed"] for v in test.reports]==[a,3-a]
    assert np.allclose([v["t"] for v in test.updates],np.arange(11)*.3+102.04)
    assert all("next" not in v for v in test.updates[:-1])
    assert test.updates[-1]["next"]==3-a
    result=dict(team=team,shadow_equal=800,forced_first=a,forced_second=3-a,updates=[v["t"] for v in test.updates])
    for h in loops:h.reset(golden=True)
    assert test.branch is None and not test.updates and not test.taps and not test.released
    for i in range(50):
        x,y,z=[frame(h,i) for h in loops]
        for k in ("action","vx_m_s","vy_m_s"):assert x.get(k)==y.get(k)==z.get(k)
    loops[-1].reset()
    for i in range(675,699):frame(loops[-1],i)
    assert not test.updates and test.branch is None and not test.released
    assert loops[-1].tick(106.)["action"]=="stop"
    return result
def run():
    def check(d,r):
        return dict(network=model_check(r),log=[bench(d,r,t) for t in ("red","white")])
    d=ROOT.parent/"models"
    if (d/"relay/relay.onnx").exists():return check(d,d/"relay")
    old=ROOT/"results/pulse/mini_pulse_lab.zip"
    assert digest(old)==read(old.with_name("bundle.json"))["sha256"]
    with TemporaryDirectory() as tmp,ZipFile(old) as z:
        for k in z.namelist():
            if k.startswith("models/") and k.endswith((".json",".onnx",".npz")):z.extract(k,tmp)
        return check(Path(tmp)/"models",ROOT/"results/relay/model")
if __name__=="__main__":print(json.dumps(run(),allow_nan=False))
