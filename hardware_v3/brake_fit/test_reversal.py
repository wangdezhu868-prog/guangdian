import unittest
import numpy as np
from .reversal import measure
class TestReversal(unittest.TestCase):
    def setUp(self):
        self.r=np.array([[-150,70,20,1],[0,50,20,1],[150,40,21,1],[300,45,22,1]],float)
    def test_back(self):
        x=measure(self.r,"+x",150)
        self.assertTrue(x["behind_start_300"])
        self.assertEqual(x["signed_mm_300"],-5)
        self.assertEqual(x["cross_axis_mm_300"],2)
        self.assertAlmostEqual(x["prior_150ms_mean_signed_mm_s"],-20/.15)
    def test_axis(self):
        self.assertEqual(measure(self.r,"-x",150)["signed_mm_300"],5)
        self.assertEqual(measure(self.r,"+y",150)["signed_mm_300"],2)
    def test_order(self):
        with self.assertRaises(ValueError):measure(self.r[::-1],"+x",150)
    def test_gap(self):
        with self.assertRaises(ValueError):measure(self.r,"-x",120)
        with self.assertRaises(ValueError):measure(self.r[:-1],"-x",150)
    def test_missing(self):
        self.r[0,3]=0
        with self.assertRaises(ValueError):measure(self.r,"+y",150)
        self.r[0,3]=np.nan
        with self.assertRaises(ValueError):measure(self.r,"-y",150)
