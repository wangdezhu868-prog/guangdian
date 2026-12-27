"""Shadow-only control, calibration and ablation contracts."""
import unittest
import numpy as np
from strategy_v2 import pilot294 as pilot,duel294_live as duel
from strategy_v2.anticipate294 import OUT
from strategy_v2.bank294 import Scores,interpret
from strategy_v2.path294_check import verify

class Shadow(unittest.TestCase):
    def setUp(self):
        with np.load(OUT/"shadow.npz") as z:
            self.x=z["x"][:4];self.p=z["plan"][:4]
    def test_stale(self):
        self.x[:,-1,6]=0
        for k in ("dueling","blind"):
            self.assertFalse(duel.predict(self.x,self.p,k).any())
        self.assertEqual(pilot.preview(self.x[:1],self.p[:1]),dict(status="stale",recommended=0,executed=0))
    def test_gap(self):
        self.x[:,1,20]=self.x[:,0,20]
        with self.assertRaises(ValueError):pilot.preview(self.x[:1],self.p[:1])
    def test_off_grid(self):
        self.x[:,:,20]+=.6/120
        with self.assertRaises(ValueError):pilot.preview(self.x[:1],self.p[:1])
    def test_disconnected_head(self):
        self.assertEqual(set(duel.outputs(self.x,self.p,"blind")),{"warning","credit"})
        self.assertEqual(duel.outputs(self.x,self.p)["change"].shape,(4,3,4,3))
        with self.assertRaises(ValueError):duel.outputs(self.x,self.p,"default")
    def test_type(self):
        with self.assertRaises(ValueError):duel.outputs(self.x.astype(float),self.p)
        self.x[0,1,3]=np.nan
        with self.assertRaises(ValueError):duel.predict(self.x,self.p)
    def test_one_car(self):
        with self.assertRaises(ValueError):pilot.preview(self.x,self.p)
    def test_score_boundary(self):
        p=np.zeros((1,2,65))
        p[0,0,3]=p[0,1,4]=1.
        np.testing.assert_array_equal(interpret(p),[[3,4,0,1,3,4]])
        with self.assertRaises(ValueError):Scores("oracle")
        with self.assertRaises(ValueError):Scores().predict(dict(x=self.x,h=np.ones((4,1))))
    def test_windows(self):
        with pilot.models() as src:
            obj=pilot.Pilot("white",models_root=src)
            value=pilot.run(obj,pilot.sample("white"))
            self.assertEqual([round(t["time_s"]) for t in value["early"]],[36,60,90])
            self.assertTrue(all(t["executed"]==0 for t in value["early"]))
            self.assertEqual(len(value["windows"]),3)
            self.assertFalse(value["stops"] or value["missed"] or value["early_missing"])
    def test_review(self):
        done=(OUT.parent/"fuse294/paths.json").exists()
        self.assertEqual(verify(not done)[1][2],766)
if __name__=="__main__":unittest.main()
