"""Cross-fitted action backup, stop classification, log ordering and presentation integrity."""
from pathlib import Path
import io,json
import numpy as np
import pytest
from strategy_v2.reserve_backward import backup,target,select
from strategy_v2.reserve_log import sample,parse,feed,write,replay
from strategy_v2.reserve_inputs import features
from strategy_v2.reserve_data import in_goal
from strategy_v2.reserve_view import bitmap
from strategy_v2.reserve_live import Predictor

def test_backup_value_order():
    mid=dict(x=np.ones((2,2)),returns=np.array([[2,1,0,1,2,4,3,1,2]]*2),risk=np.zeros((2,9)))
    late=dict(legal=np.array([True,True,False,True,True,True]))
    q=np.array([[0,.1,.2],[0,.33,.40],[0,.65,.35]]*2)
    b=backup(mid,late,q)
    np.testing.assert_allclose(b["exact"],[[0,2,1.5],[0,2,.5]])
    np.testing.assert_allclose(b["greedy"],[[0,-.5,.5],[0,-.5,.5]])
    np.testing.assert_allclose(b["max"],[[0,-.30,.3],[0,-.30,.95]])
    assert select(q,late["legal"]).tolist()==[2,2,0,2,2,1]

def test_source_cost():
    s=dict(returns=np.array([[2,3,4],[2,1,0]]),risk=np.array([[0,1,0],[1,1,0]]))
    np.testing.assert_allclose(target(s),[[0,.35,1],[0,-.5,-.85]])

def test_packet_basics(tmp_path):
    p=tmp_path/"sample.jsonl"
    write(p,sample("white"))
    with p.open("r",encoding="utf8") as f:data=list(parse(f))
    assert len(data)==800 and data[0]["camera"]["pieces"][0]["team"]=="white"
    with pytest.raises(FileExistsError):write(p,[])
    with pytest.raises(ValueError):list(parse(io.StringIO("error")))
    with pytest.raises(ValueError):feed(None,{"tick":0,"score":[5,6]})
    with pytest.raises(ValueError):feed(None,{"tick":1,"camera":dict(time=1,frame="body",units="mm")})

def test_bit_order_and_boundary():
    p=np.zeros((2,32,2),"f")
    p[:,:]=[.33,1.]
    p[0,0,0]=np.float32(.0335)
    p[0,31,0]=np.float32(.3665)
    p[1,31,0]=np.float32(.3665)
    bits=bitmap(in_goal(p,np.ones((2,32),int)))
    assert bits.tolist()==[2147483646,2147483647]

def test_model_mask_permutation():
    d=Path(__file__).resolve().parents[1]/"results/reserve/model"
    if not (d/"trained.json").exists():pytest.skip("no weights")
    model=Predictor(d)
    with np.load(d/"fixture.npz",allow_pickle=False) as f:x,p,h=(f[k] for k in ("x","p","h"))
    orig=model.run(x,p,h)
    a=p.copy()
    for i in range(len(a)):a[i]=a[i,np.random.default_rng(i).permutation(32)]
    alt=model.run(x,a,h)
    for u,v in zip(orig,alt):np.testing.assert_allclose(u,v,atol=2.e-5)
    q=orig[0].reshape(len(x),3,3,5,5)
    np.testing.assert_allclose(1-np.trace(q,axis1=-1,axis2=-2),orig[1],atol=2.e-5)
    with pytest.raises(ValueError):model.run(x,p.astype(float),h)
