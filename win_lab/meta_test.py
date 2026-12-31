import unittest
from types import SimpleNamespace

import numpy as np

from win_lab.meta_algorithms import Library, SeriesSelector, Encounter, catalog


class MetaPolicyTests(unittest.TestCase):
    def test_missing_counterfactual_raises(self):
        row=dict(seed=1,red="a",white="b",winner="undecided")
        with self.assertRaisesRegex(ValueError,"Missing"):
            catalog([row],[1],["a"],["b"])
        mirrored=dict(row,red="b",white="a",winner="white")
        data=catalog([row,mirrored],[1],["a"],["b"])
        np.testing.assert_equal(data.reshape(-1),[1,2])

    def test_evidence_updates_only_after_a_result(self):
        # Opponent 0 loses to arm 0 and opponent 1 loses to arm 1.
        seed=np.array([[2,0],[0,2]])
        data=np.tile(seed,(3,2,1,1))
        lib=Library(("a","b"),data,np.ones((3,2,7)))
        choose=SeriesSelector(lib,"bayes_response",1)
        first=choose.choose(0)
        self.assertEqual(first,0)
        np.testing.assert_allclose(choose.belief,[.5,.5])
        choose.feedback(first,0)
        self.assertGreater(choose.belief[1],choose.belief[0])
        self.assertEqual(choose.choose(0),1)

    def test_live_session_requires_feedback(self):
        data=np.tile(np.array([[2,0],[0,2]]),(3,2,1,1))
        lib=Library(("a","b"),data,np.ones((3,2,7)))
        live=Encounter(lib,"ucb",12)
        state=SimpleNamespace(pieces=[])
        self.assertIn(live.choose(state,"red"),lib.arms)
        with self.assertRaises(ValueError):
            live.choose(state,"red")
        live.finish("mass_pending")
        self.assertIn(live.choose(state,"white"),lib.arms)


if __name__=="__main__":
    unittest.main()
