from types import SimpleNamespace
import pytest
from strategy_v2.lanes_log import recorded_tick
from hardware_v3.stop.log import Recorder,load

def test_full_callback_log(tmp_path):
    path=tmp_path/"fake.jsonl"
    q={.6:(300.,1200.),1.2:(600.,1100.),3.:(1000.,1300.)}
    actual={1.2:(2300.,1100.),3.:(2600.,1300.)}
    policy=SimpleNamespace(reports=[{"t":102.04}],forecast_mm=lambda:actual)
    loop=SimpleNamespace(golden=False,policy=policy,tick=lambda t:dict(action="hold_goal",if_read=dict(read_mm=q)))
    with Recorder(path,run_id="Test",source="synthetic") as rec:
        for ms in [40,640,102040,102041,102190]:
            t=100000+ms*1000000
            recorded_tick(loop,rec,epoch_ns=100000,clock_ns=iter((t,t+7000000)).__next__)
        rec.segment(100000,111000000000)
    h,s=load(path)
    assert h["source"]=="synthetic"
    rows=s["forecast"]
    assert len(rows)==3 and rows[0]["ready_ns"]==47100000
    assert rows[-1]["positions_mm"]=={"1.2":[2300.,1100.],"3.0":[2600.,1300.]}

@pytest.mark.parametrize("mode",["gold","timeout","no sample"])
def test_no_stale_rows(mode):
    loop=SimpleNamespace(golden=(mode=="gold"),policy=SimpleNamespace(reports=[]),
         tick=lambda _:dict(action="stop" if mode=="timeout" else "hold_goal"))
    recorded_tick(loop,None,epoch_ns=0,clock_ns=lambda:103000000000)
    with pytest.raises(ValueError):recorded_tick(loop,None,epoch_ns=30,clock_ns=lambda:1)
