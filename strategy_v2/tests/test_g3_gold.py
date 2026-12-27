import numpy as np
import pytest
from strategy_v2.g3_report import unpack,compare


def test_pair_keeps_complete_slots():
    shape=(3,2,1,2,2)
    n=int(np.prod(shape))
    valid=[1]*n
    valid[-1]=0
    q=dict(winner=([0,1,-1,0]*6),valid=valid,gold_time=[10]*n,risk=[[0,0,0]]*n)
    keep,p,*_=unpack(q,shape)
    assert keep.tolist()==[[[True,True]],[[True,False]]]
    assert p[1,0,0].tolist()==[[1.,1.],[.5,0.]]


def test_compare_paired_boards():
    a=np.zeros((2,4,6,2))
    k=np.ones(a.shape[:-1],bool)
    k[0,2,3]=False
    v=compare("points",a,a+.5,k)
    assert v["n"]==94 and v["gain"]==47
    assert v["delta_pp"]==50 and v["ci_pp"]==[50.,50.]
    assert compare("wins",a,a,k)["ci_pp"]==[0.,0.]
    with pytest.raises(ValueError):
        compare("wins",a,a,k&False)


def test_group_schedule(tmp_path):
    from strategy_v2.g3_eval import schedule,OPPONENTS,ARMS,SEEDS
    seeds,pairs,masks=schedule(tmp_path,SEEDS[0],3)
    n=2*3*len(OPPONENTS)
    assert len(seeds)==len(ARMS)*2*n
    for w in range(0,len(seeds),2):
        assert pairs[w]==pairs[w+1][::-1]
        assert masks[w]==masks[w+1][::-1]==(False,bool(w//n%2))
        assert seeds[w]==seeds[w+1]==SEEDS[0]+w//2%3
