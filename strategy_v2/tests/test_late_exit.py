import numpy as np
import pytest
from strategy_v2.release_live import ReleaseLivePolicy
from strategy_v2.end_trigger import need_release
from strategy_v2.end_release_report import provenance,group

def test_trigger():
    s=np.zeros((9,16),np.float32);s[:,0]=8;s[0,0]=0
    now=np.zeros((9,6),np.float32);now[:,3]=.15
    now[1,3]=.14;now[2,2]=.2;now[3,3]=np.nan
    k=np.zeros((9,7),np.float32);k[:,0]=1000
    k[4,0]=-1;k[5,4]=.45;k[6,4]=-.01;k[7,4]=np.inf
    np.testing.assert_array_equal(need_release(s,now,k),np.arange(9)==8)

@pytest.mark.parametrize("mode,expected",[("probe",2),("direct",1)])
def test_release_call(mode,expected):
    p=ReleaseLivePolicy.__new__(ReleaseLivePolicy)
    p.exit_mode=mode;p.checked=False;p.warm_frames=9;p._forecast_at=102.03
    p.state=np.zeros((1,16),np.float32);p.state[0,[0,15]]=[8,1]
    p.now=np.array([[0,4,.12,.58,.5,.5]],np.float32)
    p.future=np.zeros((1,6,3,6),np.float32)
    p.code=np.array([4],np.int32);p.side=np.array([0])
    p.context=np.zeros((1,152),np.float32)
    k=np.array([2320.,960,0,0,.2,0,0])
    car=np.array([225.,1020,0,0,0,0,0])
    _,_,_,choice=p._choose(102.03,car,k,np.zeros(12))
    assert choice[0]==expected==p.record["option"] and p.checked and p.record["active"]
    assert p.state[0,15]==0

def test_protocol_fields():
    assert provenance()["arms"]==["read","probe","direct","repeat"]
def test_trigger_effect():
    n=15
    w=np.repeat(np.array([[0],[1],[1],[0]]),n,axis=1)
    z={k:w for k in ("win","points","reg","gold","risk","hit","cash","dir","t3","t6","t9","t13.5","t18","score")}
    z.update(valid=w>=0,real=w[0],board=np.arange(n))
    out=group(z,np.ones(n,bool),list("abcd"))
    assert out["effect"]["probe_win"]["mean"]==100 and out["effect"]["probe_direct_win"]["mean"]==0
    assert out["effect"]["probe_t6"]["mean"]==1 and out["worst_bounds_pp"]==[100.,100.]
