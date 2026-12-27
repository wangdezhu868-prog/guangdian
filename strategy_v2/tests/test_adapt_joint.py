import pytest
import numpy as np
from strategy_v2.adapt_joint import reconcile
def test_joint_frechet_bounds():
    u,v,x,y=np.random.default_rng(53).uniform(size=(4,250))
    q=reconcile(u,v,x,y)
    assert np.min(q)>=0.
    np.testing.assert_allclose(q.sum(1),1.)
    np.testing.assert_allclose(q[:,2]+q[:,3],u)
    np.testing.assert_allclose(q[:,1]+q[:,3],v)
    np.testing.assert_allclose(q[:,1]-q[:,2],v-u,atol=1.e-12)
    np.testing.assert_allclose(q,reconcile(u,v,q[:,1],q[:,2]),atol=1.e-12)
    # Test against a brute force grid of feasible joint distributions.
    s=np.linspace(np.maximum(0.,u+v-1.),np.minimum(u,v),201)
    assert ((((v-s-x)**2+(u-s-y)**2).min(0)+1.e-12)>=(q[:,1]-x)**2+(q[:,2]-y)**2).all()
    with pytest.raises(ValueError):reconcile(.1,.2,.3,np.nan)
    np.testing.assert_array_equal(reconcile(1,0,1,0),[0,0,1,0])
