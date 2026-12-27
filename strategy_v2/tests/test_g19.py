"""G19 CPU timeline, intervention guards, branching and sealed evidence."""
from unittest import TestCase
import copy
import numpy as np
from strategy_v2.g19_online import Session,examples
from strategy_v2.g19_check import exercise,negative
from strategy_v2.g19_live import best,seal,OUT,read,feed
from strategy_v2.g19_fit import arrays,folds,selected,summary
from strategy_v2.g19_gpu import motion
class TestG19(TestCase):
    def test_advice(self):
        s=Session();items=examples()
        for item in items:exercise(s,item)
        negative(s,items)
    def test_prior_is_actual_intervention(self):
        s=Session();frames=examples()[0]["frames"]
        s.feed(frames[0]);s.feed(frames[1])
        a,b=s.first
        np.testing.assert_array_equal(a,np.array(frames[1]["local"],dtype="f"))
        np.testing.assert_array_equal(b,np.array(frames[1]["own"],dtype="f"))
        self.assertFalse(np.array_equal(a,frames[0]["local"]))
        self.assertEqual(s.feed(frames[2])["stage"],"recheck")
    def test_no_desync(self):
        s=Session()
        for k in ("local","own"):
            with self.subTest(k=k):
                frames=copy.deepcopy(examples()[0]["frames"])
                s.reset();s.feed(frames[0])
                frames[1][k][0][0]+=.001
                with self.assertRaises(ValueError):s.feed(frames[1])
                self.assertTrue(s.closed)
    def test_no_late_action(self):
        s=Session()
        frames=copy.deepcopy(examples()[0]["frames"])
        s.feed(frames[0]);s.feed(frames[1]);frames[2]["active"]=False
        self.assertEqual(s.feed(frames[2]),dict(status="ended",executed=False,next=None))
    def test_availability(self):
        x=np.zeros((5,6,30),"f");x[:,-1,11]=1.;x[:,-1,0]=1500
        x[1,-1,11]=0;x[2,-1,23]=.45;x[3,-1,0]=2580
        q=np.zeros((5,9,2));q[:,6,0]=1.;q[:,3,:]=[.2,.4]
        decision,plans=best(0,q,x,[True]*4+[False])
        np.testing.assert_array_equal(decision,[2,0,0,0,0])
        np.testing.assert_array_equal(plans,decision*3)
    def test_feed(self):
        x=np.zeros((4,6,30));e=x+1
        g=feed(1,x,e,[0,1,1,0],[2,1,1,0])
        np.testing.assert_array_equal(g["early"],e)
        np.testing.assert_array_equal(g["meta"][:,1:].argmax(-1),[3,2,2,1])
        with self.assertRaises(ValueError):feed(0,x,e,[0,1,1,0],[0,3,1,0])
    def test_guard(self):
        n=7
        v=np.zeros((n,2));v[:,0]=.6;v[1,0]=.38
        car=np.ones((n,2))*1000;car[2,1]=1810
        kin=np.zeros((n,5));kin[3,4]=.45;kin[4,1]=1100
        init=np.zeros((n,28));init[:,24]=210.
        valid=np.ones(n,bool);valid[5]=False
        a=np.full(n,2);a[6]=1
        u=motion(a,0,v,valid,car,kin,init)
        np.testing.assert_allclose(u[0],[0,.38]);np.testing.assert_allclose(u[6],[.325,0])
        np.testing.assert_array_equal(u[1:6],v[1:6])
        np.testing.assert_array_equal(motion(a,2,v,valid,car,kin,init)[:6],v[:6])
    def test_fold_replay(self):
        d,t=arrays();p=read(OUT/"fit.json");method=p["choice"]
        np.testing.assert_array_equal(np.stack([b for a,b in list(folds(d))[:4]]).sum(0),1)
        with np.load(OUT/(method+"_cv.npz")) as f:u,v=selected(d,t,f["value"])
        self.assertEqual(summary(d,u),p["cv"][method]["commit"])
        self.assertEqual(summary(d,v),p["cv"][method]["closed"])
    def test_frozen(self):
        self.assertEqual(seal(),read(OUT/"score.json")["setup"])
        self.assertEqual(read(OUT/"score.json")["primary"]["n"],read(OUT/"sessions.json")["total"])
