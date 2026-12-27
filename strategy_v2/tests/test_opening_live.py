"""Verify optional deployment against the GPU game's decision equation."""
import numpy as np
import pytest
import torch
from strategy_v2.tests.test_mind import sample
from strategy_v2.opening_live import substitute
from strategy_v2.mind_features import prime
from strategy_v2.feint_plan import step

@pytest.mark.parametrize("variant",["wait","direct","read"])
@pytest.mark.parametrize("color",[0,1])
def test_only_one_opening(variant,color):
    ctx,now,future,car,kin,sums,side,before=sample(1)
    if color:
        side[0]=1
        car[:,0]=3000.-car[:,0]
        kin[:,0]=3000.-kin[:,0]
    after=before.copy()
    step(np,np.array([4]),20.1,ctx,now,future,car,kin,sums,side,after)
    assert after[0,0]==1
    old=after.copy()
    for t in (19.95,20.15,20.25):
        assert substitute(variant,t,before,after,car,kin,side,ctx,now,future,sums) is None
    np.testing.assert_array_equal(after,old)
    y=substitute(variant,20.1,before,after,car,kin,side,ctx,now,future,sums)
    if variant=="read":
        assert y is None
        np.testing.assert_array_equal(after,old)
        return
    x=[torch.tensor(z) for z in (ctx,now,future,car,kin,sums,side,before)]
    prime(torch,torch.tensor([int(variant=="direct")]),20.1,x[3],x[4],x[6],x[7])
    expected=step(torch,torch.tensor([4]),20.1,*x)
    np.testing.assert_allclose(after,x[7].numpy(),atol=1.e-6)
    for a,b in zip(y[:2],expected):np.testing.assert_array_equal(a,b.numpy())
    if variant=="wait":
        assert after[0,0]==0 and after[0,10]==0 and np.isclose(after[0,5],24.9)

@pytest.mark.parametrize("case",["stale","missing","not_draw","previous"])
def test_ignore_unavailable(case):
    ctx,now,future,car,kin,sums,side,before=sample(1)
    after=before.copy()
    after[0,0]=1
    if case=="stale":kin[0,4]=.45
    if case=="missing":kin[0,0]=-1.
    if case=="not_draw":after[0,0]=3
    if case=="previous":before[0,10]=1.
    assert substitute("wait",20.1,before,after,car,kin,side,ctx,now,future,sums) is None
