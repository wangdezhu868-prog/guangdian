"""Independent CPU control test, forced choices limited to interface verification."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from time import perf_counter
import json
import numpy as np
from strategy_v2.reserve_inputs import KEYS,decide
from strategy_v2.reserve_live import ReservePolicy,Predictor
from strategy_v2.reserve_back_live import BackwardPolicy
from strategy_v2.pulse_data import read,digest,ROOT
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.watch_live import WatchLivePolicy
def model_check(folder):
    g=Predictor(folder)
    f=folder/"fixture.npz"
    assert digest(f)==read(folder/"trained.json")["fixture"]
    with np.load(f,allow_pickle=False) as z:
        x,p,h=z["x"],z["p"],z["h"]
        y=g.run(x,p,h)
        err=max(float(abs(z[k]-v).max()) for k,v in zip(KEYS,y))
        assert err<.0005
        perm=g.run(x,p[:,::-1],h)
        drift=max(float(abs(v-w).max()) for v,w in zip(y,perm))
        assert drift<.0001
        lat=[]
        for j in range(208):
            i=j%len(x)
            t=perf_counter()
            pred=g.run(x[i:i+1],p[i:i+1],h[i:i+1])
            best,q=decide(pred,np.ones(1,bool),bool(h[i,-1]))
            lat.append((perf_counter()-t)*1.e3)
            assert np.allclose(pred[1],y[1][i:i+1],atol=2.e-5)
        for bad in (x[:,:0],x.astype(float),x[:,:,:60],np.full_like(x,np.nan)):
            try:g.run(bad,p,h)
            except ValueError:continue
            raise RuntimeError("bad history accepted")
    return dict(n=len(x),max_error=err,permutation=drift,p50_95_99=np.percentile(lat[8:],[50,95,99]).tolist())
def bench(d,r,team):
    opts=dict(regular_model=d/"psro_br_2.onnx",golden_model=d/"ppo_generalist.onnx",models=d/"watch",
       end_models=d/"endplan",opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
       gain_model=d/"gain.onnx")
    ref=WatchLivePolicy(team,mode="observe",**opts)
    new=ReservePolicy(team,reserve=r,pulse=d/"pulse",**opts)
    test=ReservePolicy(team,reserve=r,pulse=d/"pulse",mode="reserve",**opts)
    # Exercise every window independently of data-dependent gate activations.
    expected=[1,2,1] if team=="red" else [2,1,2]
    orig=test._point
    def forced(i,ready):
        v,item=orig(i,ready)
        return expected[i],item
    test._point=forced
    other=BackwardPolicy(team,reserve=r,pulse=d/"pulse",method="exact",record_only=True,**opts)
    loops=[SensorLoop(b) for b in (ref,new,test,other)]
    def frame(h,i):
        t=i*.15
        sign=1 if team=="red" else -1
        h.pose(t,(1500.-sign*1110.,995.))
        h.camera(t,dict(units="mm",frame="field",pieces=[dict(x=1500.-sign*1190.,y=920.,team=team,value=3)]))
        h.radar(t,(1500.+sign*(1000.-(i%50)*12.),1050.),(0.,0.))
        return h.tick(t+.04)
    for i in range(800):
        x,y,z,b=[frame(h,i) for h in loops]
        for key in ("action","vx_m_s","vy_m_s","intent","skill","stage"):
            assert x.get(key)==y.get(key)==b.get(key),(team,key,i)
        assert np.isfinite([z["vx_m_s"],z["vy_m_s"]]).all()
    assert new.path==[0,0,0] and not new.released and not new.abort and len(new.reports)==3
    assert test.path==expected and test.released and not test.abort and len(test.reports)==3
    stamps=[float(g["t"]) for g in test.reports]
    assert np.allclose(stamps,[102.04,105.04,111.04])
    for policy in (new,test):
        assert [len(v["adjusted"]) for v in policy.reports[1:]]==[9,3]
        assert all(v["ready"] for v in policy.reports)
    assert len(other.reports)==3 and not other.abort and not other.released
    assert [len(w["advantage"]) for w in other.reports[1:]]==[3,3]
    result=dict(team=team,shadow_equal=800,backward_shadow=800,forced=expected,windows=stamps)
    for h in loops:h.reset(golden=True)
    assert not test.reports and not test.slots and test.path==[0,0,0] and not test.released
    for i in range(50):
        x,y,z,b=[frame(h,i) for h in loops]
        for k in ("action","vx_m_s","vy_m_s"):assert x.get(k)==y.get(k)==z.get(k)==b.get(k)
    loops[2].reset()
    for i in range(675,750):frame(loops[2],i)
    assert not test.reports and not test.released and test.path==[0,0,0]
    assert loops[2].tick(115.)["action"]=="stop"
    return result
def run():
    def check(d,r):
        return dict(network=model_check(r),log=[bench(d,r,t) for t in ("red","white")])
    d=ROOT.parent/"models"
    if (d/"reserve/reserve.onnx").exists():return check(d,d/"reserve")
    old=ROOT/"results/relay/mini_relay_lab.zip"
    assert digest(old)==read(old.with_name("bundle.json"))["sha256"]
    with TemporaryDirectory() as tmp,ZipFile(old) as z:
        for k in z.namelist():
            if k.startswith("models/") and k.endswith((".json",".onnx",".npz")):z.extract(k,tmp)
        return check(Path(tmp)/"models",ROOT/"results/reserve/model")
if __name__=="__main__":print(json.dumps(run(),allow_nan=False))
