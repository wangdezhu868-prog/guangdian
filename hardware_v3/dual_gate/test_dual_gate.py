"""Geometry and frozen paired-comparison checks. No fitting, CAD or GPU."""
import unittest
from hardware_v3.dual_gate import study, recount
import numpy as np

class TestDualGate(unittest.TestCase):
    def test_teams(self):
        # Red looks toward world -X. White looks toward +X. Local +Y is always camera left.
        a=study.camera_frame(np.array([[-215,100],[215,-100.]]),np.array([0,1],dtype=np.uint8))
        np.testing.assert_array_equal(a,[[215,100],[215,100]])
        v=study.visibility(a,np.array([[1250,0.]]*2))
        self.assertTrue(v['full'].all())

    def test_three_different_edges(self):
        # 180.5 is board contact; 186.11 is nominal CAD clearance; 198.50 is the ROI disk limit.
        x=np.array([164.,165.,180.5,186.10,186.12,198.49,198.51,615.,616.])
        v=study.visibility(np.column_stack([x,0*x]),np.array([[1250.,0]]*len(x)))
        np.testing.assert_array_equal(v['center'],[0,1,1,1,1,1,1,1,0])
        np.testing.assert_array_equal(v['full'],  [0,0,0,0,1,1,1,1,0])
        np.testing.assert_array_equal(v['inner'], [0,0,0,0,0,0,1,0,0])

    def test_actual_occluder(self):
        xy=np.array([[600.,0]]*2)
        enemy=np.array([[340,0],[340,600.]])
        v=study.visibility(xy,enemy)
        np.testing.assert_array_equal(v['no_self'],[1,1])
        np.testing.assert_array_equal(v['full'],[0,1])
        np.testing.assert_array_equal(v['center'],[0,1])

    def test_station_pairs(self):
        from hardware_v3.dual_gate.targets import generate
        rows=generate()
        self.assertEqual(len(rows),76)
        for red,white in zip(rows[:38],rows[38:]):
            for k in ('car_X','disc_X'): self.assertEqual(red[k]+white[k],3000)
            for k in ('car_Y','disc_Y'): self.assertEqual(red[k]+white[k],2000)
            for k in ('x_forward_mm','y_left_mm','ideal_full','strict_goal_margin_mm'):
                self.assertEqual(red[k],white[k])

    def test_locked_results(self):
        d=recount.load()
        rep=recount.report(d)
        old=study.b.read(study.b.F/'report.json')
        self.assertEqual(rep['n'],old['n'])
        for k,z in old['scores'].items():
            m=rep['methods'][k]
            self.assertEqual(m['win'],z['wins'])
            self.assertEqual(m['choices'],z['choices'])
            for metric in ('win','match_alert','points'):
                self.assertEqual(m['against']['local'][metric],z['effects']['local_'+metric])
        for key in ('inner','full','center'):
            self.assertTrue(np.all(d[key]<=d['ours']))
        self.assertTrue(np.all(d['inner']<=d['full']))
        self.assertTrue(np.all(d['full']<=d['center']))
        for q in ('full','center'):
            np.testing.assert_allclose(np.maximum(d['obs'],d[q]),d['max_'+q])
        for record in rep['methods'].values():
            for ref in record['against'].values():
                self.assertEqual(ref['flip_up']-ref['flip_down'],ref['win']['net'])
                self.assertEqual(ref['new_alert']-ref['avoided_alert'],ref['match_alert']['net'])

if __name__=='__main__':
    unittest.main()
