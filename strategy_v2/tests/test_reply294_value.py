from pathlib import Path
import numpy as np
import pytest
from strategy_v2.reply294_worth import value
from strategy_v2.reply294_worth_eval import path
from strategy_v2.reply294_duel_check import scores,interval

def test_chance_additive():
    q=np.array([[0.,.024,.025]]*3)
    delta=np.array([[0.,.2,-.3]]*3)
    y=value(q,delta,[.5,0.,1.])
    assert np.array_equal(q[0],y[0])
    assert np.allclose(y[1],[0.,-.076,.175]) and np.allclose(y[2],[0.,.124,-.125])
@pytest.mark.parametrize("bad",[-1.,1.001,np.nan,np.inf])
def test_chance_bad(bad):
    with pytest.raises(ValueError):value(np.zeros((1,3)),np.zeros((1,3)),[bad])

def test_chance_paths():
    d=dict(mid_q=np.zeros((3,3)),mid_ready=np.array([True,True,False]),mid_draw=np.array([[0.,-.5,.5]]*3),
       end_q=np.zeros((9,3)),end_ready=np.ones(9,bool),end_draw=np.zeros((9,3)))
    d["end_q"][1,2]=.2
    d["end_q"][5,1]=.1
    d["end_q"][6,2]=.025
    assert np.array_equal(path(d,np.array([0.,1.,1.])),[5,7,0])
    assert np.array_equal(path(d,np.full(3,.5)),[0,0,0])
    d["end_ready"][5]=False
    assert np.array_equal(path(d,np.array([0.,1.,1.])),[5,6,0])

def test_referee_boundary():
    q=np.zeros((2,5,100),np.float32)
    c=np.tile([1,2]*16,(2,1));v=np.tile([3,5]*16,(2,1))
    q[:,:,4]=.0335;q[:,:,5]=.8
    q[0,:,4]=np.nextafter(np.float32(.0335),np.float32(1.))
    q[1,:,7]=2.8;q[1,:,8]=.8
    q[1,0,8]=.7335
    ok=scores(q,c,v)
    assert np.array_equal(ok[0],np.tile([3,0],(5,1)))
    assert np.array_equal(ok[1,1:],np.tile([0,5],(4,1))) and not ok[1,0].any()
def test_duel_layout_dependency():
    z=interval(np.array([1.,0.]*20))
    assert z["pp"]==50 and z["ci"]==[50.,50.]
