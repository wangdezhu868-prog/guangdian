import importlib.util
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from arena import Arena, Config, STARTS
from win_lab.warp_match import (DISKS, DT, NQ, DeviceBatch, boundary_audit, encode, field_mjcf,
                                jammed, publish, wp)


class FieldTests(unittest.TestCase):
    def test_field_contains_four_walls_two_planar_square_cars_and_32_disks(self):
        root=ET.fromstring(field_mjcf())
        self.assertEqual(len(root.findall("worldbody/geom")),4)
        bodies=root.findall("worldbody/body")
        self.assertEqual(len(bodies),DISKS+2)
        for car in bodies[:2]:
            self.assertEqual(car.find("geom").get("size"),".15 .15 .030")
            self.assertEqual([j.get("type") for j in car.findall("joint")],["slide","slide"])
        self.assertTrue(all(b.find("geom").get("size")==".0335" for b in bodies[2:]))

    def test_rule_marshalling_preserves_all_disk_identities_and_scoring(self):
        a=Arena()
        p=next(p for p in a.pieces if p.team=="white" and p.kind=="king")
        p.x,p.y=2800.,1000.
        ids=[(p.team,p.kind,p.id) for p in a.pieces]
        q=encode(a)
        self.assertEqual(q.shape,(NQ,))
        b=Arena()
        publish(b,q,np.zeros_like(q))
        self.assertEqual(b.score(),(0,10))
        self.assertEqual([(p.team,p.kind,p.id) for p in b.pieces],ids)
        np.testing.assert_allclose(encode(b),q,atol=1e-6)

    def test_only_stalled_adjacent_commanded_cars_qualify_for_referee_proxy(self):
        w=Arena(config=Config(car_width=300.,car_height=300.))
        commands=((300.,0.),(-300.,0.))
        self.assertFalse(jammed(w,commands))
        w.cars["red"].x,w.cars["red"].y=800.,1000.
        w.cars["white"].x,w.cars["white"].y=1100.,1000.
        self.assertTrue(jammed(w,commands))
        self.assertFalse(jammed(w,(commands[0],(0.,0.))))
        saved=[(p.x,p.y) for p in w.pieces]
        w.reset_mutual_jam()
        self.assertEqual(saved,[(p.x,p.y) for p in w.pieces])
        self.assertEqual((w.cars["red"].x,w.cars["red"].y),STARTS["red"])

    def test_boundary_audit_counts_uncertain_score_both_sides_of_line(self):
        w=Arena()
        r=next(p for p in w.pieces if p.team=="red" and p.kind=="king")
        b=next(p for p in w.pieces if p.team=="white" and p.kind=="rook")
        r.x,r.y=365.5,1000.
        b.x,b.y=2632.5,1000.
        audit=boundary_audit(w,2.)
        self.assertEqual(audit["red_minus_white_interval"],[-5,10])
        self.assertEqual({p["id"] for p in audit["nearby"]},{r.id,b.id})

    @unittest.skipUnless(wp is not None and importlib.util.find_spec("mujoco_warp") is not None,
                         "requires the dedicated CUDA environment")
    def test_cuda_substep_preserves_first_simultaneous_score_snapshot(self):
        wp.init()
        if not wp.is_cuda_available():
            self.skipTest("no CUDA device")
        a=Arena(golden=True)
        for team,x in (("red",200.),("white",2800.)):
            p=next(p for p in a.pieces if p.team==team and p.kind=="king")
            p.x,p.y=x,1000.
        with wp.ScopedDevice("cuda:0"):
            b=DeviceBatch([a])
            b.advance([[(0.,0.),(0.,0.)]],3)
            self.assertEqual(int(b.flags.numpy()[0]),3)
            self.assertAlmostEqual(float(b.event_time.numpy()[0]),DT,places=5)
            publish(a,b.event_q.numpy()[0],b.event_v.numpy()[0])
            self.assertEqual(a.score(),(10,10))


if __name__=="__main__":
    unittest.main()
