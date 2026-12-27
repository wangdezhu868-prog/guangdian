"""Tests for hidden-source bookkeeping, no-op routing, alternate plans and malformed inputs."""
import numpy as np
import unittest
from strategy_v2.g20_data import anchor,visible_ids
from strategy_v2.g20_live import select,args,encode,tape
from strategy_v2.g20_fit import labels,folds
class SourceTests(unittest.TestCase):
    def trace(self):
        seen=np.full((1,41,2,32,2),-1.,"f")
        state=np.full((1,41,2,32,3),-1.,"f")
        rot=np.ones((1,41,2,2),int)
        for t in range(41):
            state[0,t,1,0]=[500+t,300,t*.15]
        state[0,9:,1,0,2]=np.arange(32)*.15
        seen[0,0,1,7]=[500,300];seen[0,9,1,13]=[509,300]
        d=dict(side=np.array([0]),active=np.ones((1,41),bool),rot=rot,map=state,seen=seen,
          skill=np.full((1,41,2),10),commits=np.ones((1,41),int),slot=np.full((1,41),-1),
          phase=np.full((1,41),2),request_skill=np.full((1,41),10),
          maxscore=np.ones((1,41)),scores=np.zeros((1,41,64)),plan_xy=np.zeros((1,41,6,2)))
        d["slot"][0,[0,11]]=0
        d["commits"][0,11:]=2
        d["scores"][:,:,:2]=1.
        d["phase"][0,31:]=6
        d["active"][0,37:]=False
        return d
    def test_reused_slot(self):
        d=self.trace()
        source,hits,a=visible_ids(d)
        self.assertEqual((hits,a),(2,0))
        g=anchor(d,source)
        self.assertEqual(source[0,9,1,0],14)
        self.assertEqual(g[0,9],8)
        self.assertEqual(g[0,11],14)
        self.assertEqual(g[0,31],-1)
        self.assertEqual(g[0,39],-3)
    def test_unknown_and_tie(self):
        d=self.trace();d["seen"][0,0,1,31]=[500,300]
        source,_,amb=visible_ids(d)
        self.assertEqual(amb,1)
        self.assertEqual(anchor(d,source)[0,1],-2)
        d["slot"][0,0]=1
        with self.assertRaises(ValueError):anchor(d,source)
    def test_unmatched(self):
        d=self.trace();d["seen"][0,0,1,7,0]+=.01
        with self.assertRaises(ValueError):visible_ids(d)
    def test_uncommitted(self):
        d=self.trace();d["plan_xy"][0,4,2,1]=21.
        with self.assertRaises(ValueError):anchor(d,visible_ids(d)[0])
    def test_permutation(self):
        x=np.ones((2,6,30),"f")
        side=np.array([0,1])
        z=np.random.default_rng(4).random((2,32,6)).astype("f")
        a,b=encode(x,z,side);c,d=encode(x,z[:,::-1],side)
        np.testing.assert_array_equal(a[:,::-1],c)
        np.testing.assert_array_equal(b[:,::-1],d)
    def test_multi_label(self):
        y=np.array([[11,7,-2,-3,-1]])
        ids=np.full((1,32),-1);ids[:,1:3]=11
        z=labels(y,ids,np.ones_like(ids))
        self.assertEqual(z[0,0].sum(),2)
        self.assertEqual(z[0,1,32],1)
        self.assertEqual(z[0,2].sum(),0)
        self.assertEqual(z[0,3,34],1)
        self.assertEqual(z[0,4,33],1)
    def test_prior_inputs(self):
        with self.assertRaises(ValueError):tape(np.zeros((1,6,28)),np.zeros((1,6,2)))
        x=np.zeros((1,6,30),"f")
        with self.assertRaises(ValueError):args(1,x,x,[0],[-1],np.zeros((1,32,6)))
    def test_availability(self):
        x=np.ones((4,6,30),"f");x[:,-1,0]=1500.;x[:,-1,23]=.01
        x[1,-1,0]=2590.;x[2,-1,23]=.5;x[3,-1,11]=0.
        q=np.zeros((4,9,2));q[:,6,0]=.9;q[:,4,0]=.8;q[:,3,0]=.77
        a,b=select(0,q,x,np.ones(4,bool),.025)
        np.testing.assert_array_equal(a,[2,1,0,0])
        np.testing.assert_array_equal(b,[6,4,0,0])
        q[:,1,0]=.01
        self.assertFalse(select(1,q,x,np.ones(4,bool),.025)[0].any())
    def test_grouped(self):
        d={"board":np.tile(np.arange(12),8)}
        for x,y in list(folds(d))[:-1]:
            self.assertFalse(set(d["board"][x])&set(d["board"][y]))
if __name__=="__main__":unittest.main()
