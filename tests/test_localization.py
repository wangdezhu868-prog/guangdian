import math
import unittest

import numpy as np

from localization import BEARINGS, _hit_box, _ranges, estimate_pose


class LocalizationTests(unittest.TestCase):
    def test_noisy_prior_corrected_on_both_axes_even_with_imu_yaw(self):
        xy = [1520., 840.]
        theta = math.radians(2)
        r = _ranges(xy,theta,[0,0],np.zeros(72),np.zeros(72,bool),'clear',0.)
        estimate = estimate_pose([1540.,825.],theta,BEARINGS[::18],r[::18])
        self.assertTrue(estimate.corrected_x and estimate.corrected_y)
        self.assertLess(math.dist([estimate.x,estimate.y],xy), 4)

    def test_opponent_echo_rejected(self):
        p = estimate_pose([1505,1004],0,[0,np.pi/2,np.pi,-np.pi/2],[260,1000,1500,1000])
        self.assertEqual(p.used_rays,3)
        self.assertLess(abs(p.x-1500),2)
        p = estimate_pose([1505,1004],0,[0,np.pi/2],[260,1000])
        self.assertEqual((p.x,p.corrected_x,p.corrected_y),(1505,False,True))

    def test_blackout_retains_prior_and_reports_lost_axes(self):
        p = estimate_pose([1180,920],0,BEARINGS,np.full(72,np.nan))
        self.assertEqual((p.x,p.y,p.used_rays),(1180,920,0))
        self.assertFalse(p.corrected_x or p.corrected_y)

    def test_opponent_box_and_paired_sector_and_cardinal_dropouts(self):
        angles = np.array([0,np.pi/2,np.pi,-np.pi/2])
        r = _hit_box([500,500],np.cos(angles),np.sin(angles),[900,500])
        self.assertEqual(r[0],280)
        self.assertTrue(np.isinf(r[1:]).all())
        scene = ([500,500],0,[900,500],np.zeros(72),np.zeros(72,bool),'opponent_and_sector_loss')
        r = _ranges(*scene,8.)
        self.assertEqual(np.isfinite(r[::18]).tolist(),[False,False,True,False])
        self.assertTrue(np.isnan(_ranges(*scene,15.3)).all())


if __name__ == '__main__':
    unittest.main()
