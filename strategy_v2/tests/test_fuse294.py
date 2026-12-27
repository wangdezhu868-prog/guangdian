"""Offline contract tests for 294 response heads, alert gate and inference boundaries."""
import unittest
from pathlib import Path
import numpy as np
from strategy_v2.fuse294_fields import at_gate,FOLDER,trajectories,OUT
from strategy_v2.fuse294_policy import check,Residual,validate
from strategy_v2.anticipate294 import choose,check as check_early
from strategy_v2.stable294_policy import accept
from strategy_v2.fuse294_view_check import verify

class ObserverTests(unittest.TestCase):
    def test_threshold(self):
        q=np.array([[2.18,0.],[2.181,.38],[2.181,-.38],[2.181,.381],[2.,.4]])
        self.assertEqual(at_gate(q).tolist(),[False,True,True,False,False])
    def test_onnx(self):
        self.assertLess(max(check().values()),.0003)
    def test_baseline_guard_shared(self):
        m=Residual()
        with np.load(FOLDER/"fused_ref.npz") as z:
            f={k:z[k][:3] for k in ("local","arm","base","extra")}
        p=m.predict(f)
        self.assertTrue((p["gate"][:,:,0,:,[1,2]]==0).all())
        p["gate"][:,:,1]=np.array([0.,0.,0.,1.])
        with self.assertRaises(ValueError):validate(p)
    def test_invalid(self):
        m=Residual()
        with np.load(FOLDER/"fused_ref.npz") as z:
            f={k:z[k][:4] for k in ("local","arm","base","extra")}
        f["extra"][0,-1]=np.nan
        with self.assertRaises(ValueError):m.predict(f)
    def test_incomplete(self):
        for n in (0,160,170,172):
            with self.assertRaises(ValueError):trajectories(np.zeros((1,n,58),"f"),None)
    def test_accept(self):
        u=np.zeros((3,3,3,3));p=u.copy()
        u[:,:,1,0]=.1
        p[0,:,1,0]=.001
        u[1,:,1,0]=.024
        old=np.array([0,0,0])
        use=np.ones(3,dtype=bool)
        self.assertEqual(accept(u,p,old,old+1,use,False).tolist(),[0,0,1])
    def test_early(self):
        z=dict(credit=np.full((5,3,4,4),-.5),warning=np.zeros((5,3,5)))
        z["credit"][:,:,1,-1]=.3
        z["credit"][1,0,1,-1]=-.001
        z["warning"][2,1,2]=.001
        z["credit"][3,:,3,-1]=.5
        self.assertEqual(choose(z,np.array([1,1,1,1,0],bool)).tolist(),[2,0,0,4,0])
    def test_early_margins(self):
        q=np.array([1.,0.,0.,0.,0.])
        a=np.broadcast_to(q,(2,3,3,5))
        b=np.broadcast_to(np.outer(q,q).reshape(25),(2,3,4,3,25))
        g=np.broadcast_to(np.array([0.,0.,0.,1.]),(2,3,4,3,4))
        s=dict(origin=a,counter=b,gate=g,credit=np.zeros((2,3,4,4)),warning=np.zeros((2,3,5)),change=np.zeros((2,3,4,3)))
        check_early(s)
        s["change"][:]=.45
        with self.assertRaises(ValueError):check_early(s)
    def test_review(self):
        self.assertGreater(verify(OUT/"review.html"),0)
if __name__=="__main__":unittest.main()
