"""Check tree optimization against exhaustive splitting and the frozen trajectory files."""
import unittest
import numpy as np
from strategy_v2.fuse294_veto import review,search,decide
from strategy_v2.fuse294_veto_eval import evalset,read,DEST,MODEL,sha

def exhaustive(x,r,m,d):
    v=max(r.sum(),0)
    if d:
        for col in x.T:
            for t in sorted(set(col)):
                a=col<=t
                if min(a.sum(),(~a).sum())>=m:
                    v=max(v,exhaustive(x[a],r[a],m,d-1)+exhaustive(x[~a],r[~a],m,d-1))
    return v
class TestPolicyTree(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(59)
        for n in (3,8,15,23):
            x=rng.integers(0,7,(n,3))
            r=rng.integers(-7,5,n)
            for m in (1,3):
                value,t=search(x,r,m)
                self.assertEqual(value,exhaustive(x,r,m,2))
                self.assertEqual(value,r[decide(x,t)].sum())
    def test_fallback(self):
        x=np.ones((70,2));y=np.zeros(70,dtype=int)
        self.assertFalse(decide(x,search(x,y)[1]).any())
        e=np.zeros((2,6));r=np.zeros((2,42))
        accepted=review(np.array([True,False]),e,r,dict(accept=True))
        np.testing.assert_array_equal(accepted,[True,False])
        r[0,5]=np.nan
        with self.assertRaises(ValueError):review(np.zeros(2,bool),e,r,dict(accept=True))
    def test_replay(self):
        report=read(DEST/"veto_score.json")
        self.assertEqual(report["model"],sha(MODEL))
        for name,q in report["results"].items():
            f=DEST/("veto_"+name+".npz")
            self.assertEqual(sha(f),q["raw"])
            with np.load(f) as data:self.assertEqual(q["rows"],evalset(dict(data)))
if __name__=="__main__":unittest.main()
