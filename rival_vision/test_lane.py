"""Causal observer and locked-heading, one-request counterfactuals."""
from copy import deepcopy
from math import dist
import unittest

from . import lane_open as o, lane_scan as data

HOST = "phase/8130000_415_continue_watch_fixed_nominal_host"


def source(key=HOST):
    return next((i,z) for k,i,z in data.corpus() if k==key)


def hit(x,score=.7):
    return dict(box=[x,50,320,150],score=score)


def series(x=180,step=6):
    return [(i*50,hit(x+step*i)) for i in range(4)]


class TestSignal(unittest.TestCase):
    def test_crop_halves_centroid_motion(self):
        stats = o.measure(series(),1)
        self.assertEqual(stats["inner"],dict(slope=120.,delta=18.,outward=True))
        self.assertEqual(stats["center"],dict(slope=60.,delta=9.,outward=False))

    def test_mirror(self):
        reflected = [(t,dict(h,box=[0,50,320-h["box"][0],150])) for t,h in series()]
        self.assertEqual(o.measure(reflected,-1),o.measure(series(),1))
        self.assertIsNone(o.measure(reflected,1))

    def test_inward_and_deadband(self):
        self.assertFalse(o.measure(series(235,-8),1)["inner"]["outward"])
        self.assertIsNone(o.measure(series(175),1))

    def test_missing_low_score_or_gap(self):
        for item in ((50,None),(50,hit(190,.19)),(51,hit(190)),(50,hit(319))):
            group = series()
            group[1] = item
            self.assertIsNone(o.measure(group,1))

    def test_known_action_switch(self):
        _,z = source()
        first = o.first(z)
        self.assertEqual((first["anchor_ms"],first["t_ms"],first["now"],first["skill"]),(200,950,1050,10))
        self.assertFalse(first["stationary"])

    def test_prefix_independent_of_future(self):
        _,z = source()
        cue = o.first(z)
        del z["samples"][8:]
        del z["trace"]["rows"][8:]
        z["key"] = None
        z["packets"] = [p for p in z["packets"] if p.get("side_ready",9999)<=1050]
        self.assertEqual(o.first(z),cue)

    def test_missing_evidence(self):
        _,base = source()
        for stamp,edit in ((850,lambda p:p["event"].update(proposal=None)),
                           (950,lambda p:p.update(side_ready=1051)),
                           (800,lambda p:p.update(side_ready=901))):
            z = deepcopy(base)
            packet = next(p for p in z["packets"] if p["ms"]==stamp)
            edit(packet)
            self.assertNotIn(1050,[v["now"] for v in o.observations(z)])

    def test_no_consumed_fix(self):
        _,z = source()
        z["trace"]["rows"][2]["policy_use"]["fix"] = None
        self.assertIsNone(o.first(z))

    def test_mismatched_pair(self):
        _,z = source()
        z["trace"]["rows"][7]["policy_use"]["camera"]["exposure_ns"]["rear"] += 1
        self.assertNotIn(1050,[v["now"] for v in o.observations(z)])

    def test_non_monotone(self):
        _,z = source()
        obs = o.Observer(z["trace"]["start_ns"])
        row = z["trace"]["rows"][0]
        obs.observe(0,row,{},{})
        with self.assertRaises(ValueError):
            obs.observe(0,row,{},{})

    def test_archive_and_no_empty_release(self):
        report = data.scan()
        self.assertEqual(len(report["cases"]),218)
        self.assertFalse(any(r["events"] for r in report["cases"].values() if r["arm"]=="absent"))
        stats = report["summary"]["all"]["return"]
        self.assertGreater(stats["inner"]["n"],stats["inner_twice"]["n"])
        self.assertGreater(stats["inner_twice"]["n"],0)


class TestMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from . import lane_pulse as trial
        cls.a = trial

    def test_single_tick(self):
        info,z = source()
        a = self.a
        cue = a.variant_choices(z)["inner"]
        outcome = a.experiment(info,z,cue)
        arms = outcome["arms"]
        self.assertLess(abs(arms["hold"]["free_motion"]["advance_mm"]),1.)
        self.assertGreater(abs(arms["native"]["free_motion"]["side_mm"]),10.)
        self.assertGreater(arms["scout"]["free_motion"]["advance_mm"],10.)
        self.assertLess(abs(arms["scout"]["free_motion"]["side_mm"]),1.)
        self.assertEqual(arms["scout"]["judge"]["observed"]["contact_ms"],None)

    def test_drift_rejected(self):
        info,z = source()
        z["samples"][1]["motion"]["end_mm"][0] += .1
        with self.assertRaisesRegex(ValueError,"divergent prefix"):
            self.a.prefix(info,z["samples"][:2])

    def test_same_history_until_turn(self):
        a = self.a
        for tau in (.75,1.05,1.35):
            for angle in a.ANGLES:
                old = a.path(415,tau)
                self.assertEqual(old,a.path(415,tau,tau,angle))
                for j in range(1,340):
                    pt = a.path(415,tau+j*.005,tau,angle)
                    self.assertLessEqual(dist(old,pt),a.c.SPEED*.005+1.e-8)
                    old = pt

    def test_prior_return(self):
        a = self.a
        for t in (.4,.5,.75,1.1,1.8):
            self.assertLess(dist(a.path(415,t,.5,5.),a.lab.edge.turn.path(5.,"return",415,t)),1.e-7)

    def test_no_action_reuse(self):
        a = self.a
        info,z = source()
        cue = a.variant_choices(z)["inner"]
        orig = a.experiment(info,z,cue)
        z["samples"][7]["motion"] = None
        del z["samples"][8:]
        self.assertEqual(orig,a.experiment(info,z,cue))

    def test_no_absence_authorization(self):
        _,z = source("edge/watch_8241000_475_absent_watch_fixed")
        self.assertFalse(self.a.variant_choices(z))
