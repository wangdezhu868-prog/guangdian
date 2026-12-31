import unittest
from types import SimpleNamespace

from arena import Car,Piece
from contact_model import Arena
from win_lab.tactics import TACTICS,make_controller


def scenario(pieces,red=(1300,1500),white=(2800,250)):
    w=Arena()
    w.cars={"red":Car(*red),"white":Car(*white)}
    w.pieces=pieces
    w.rebuild()
    return w


def observed(w,pieces=None, time=None):
    # Deliberately contains no referee score and no simulator internals.
    return SimpleNamespace(cars=w.cars,config=w.config,limit=120.,golden=False,
                           time=w.time if time is None else time,
                           pieces=w.pieces if pieces is None else pieces)


class TacticalTests(unittest.TestCase):
    def test_scout_is_not_removal_and_scored_piece_is_physically_cleared(self):
        empty=scenario([],red=(400,1600))
        bot=make_controller("red","poach")
        bot.control(observed(empty))
        self.assertEqual(bot.plan.action,"scout_goal")
        self.assertEqual(bot.plan.piece_ids,())
        w=scenario([Piece(8,"white","king",2770,1030)],red=(2240,1600),white=(1250,250))
        bot=make_controller("red","poach")
        for _ in range(100):
            w.step(bot.control(observed(w)),(0,0))
            if w.score()[1]==0:
                break
        self.assertGreater(bot.decisions["clear_goal"],0)
        self.assertEqual(w.score(),(0,0))

    def test_intercept_targets_unscored_midfield_enemy_group(self):
        w=scenario([Piece(14,"white","king",1750,1000),Piece(17,"white","rook",1760,929),
                    Piece(11,"red","pawn",900,600)],white=(2740,180))
        bot=make_controller("red","intercept")
        bot.control(observed(w))
        self.assertEqual(bot.plan.action,"intercept_lane")
        self.assertEqual(set(bot.plan.piece_ids),{14,17})
        self.assertTrue(500<bot.plan.end[0]<2500)
        self.assertGreaterEqual(bot.plan.start[0],150)

    def test_enemy_body_blocks_the_proposed_stroke(self):
        w=scenario([Piece(1,"white","king",1520,1000)],white=(1720,1000))
        bot=make_controller("red","intercept")
        self.assertIsNone(bot._side_stroke(observed(w),"intercept_lane"))

    def test_sweep_repeats_across_lanes(self):
        w=scenario([Piece(1,"red","rook",870,850),Piece(2,"white","rook",2100,1050)],
                   red=(950,1450),white=(2840,250))
        bot=make_controller("red","sweep")
        for _ in range(300):
            w.step(bot.control(observed(w)),(0,0))
            if bot.completed["sweep_edge"]>=2:
                break
        self.assertGreaterEqual(bot.completed["sweep_edge"],2)
        self.assertGreaterEqual(bot.decisions["sweep_edge"],2)
        self.assertEqual(sum(bot.decisions[a] for a in ("return","clear_goal","intercept_lane")),0)

    def test_no_deliberate_own_goal_removal(self):
        w=scenario([Piece(1,"red","king",160,1000),Piece(2,"white","rook",231,1000)])
        bot=make_controller("red","sweep")
        self.assertIsNone(bot._side_stroke(observed(w),"sweep_edge"))
        bot.control(observed(w))
        self.assertEqual(bot.plan.action,"scan_field")

    def test_lock_reacts_to_estimated_score_and_accepts_a_passive_history(self):
        w=scenario([Piece(1,"red","rook",190,1000),Piece(2,"white","king",1590,1000)])
        bot=make_controller("red","lock")
        bot.observe(observed(w,time=85.))
        bot.observe(observed(w,time=85.))
        self.assertFalse(bot.decisions)
        bot.control(observed(w,[w.pieces[1]],time=90.))
        self.assertEqual(bot.estimated_margin,5.)
        self.assertEqual(bot.plan.action,"freeze_enemy")
        bot.observe(observed(w,[],time=105.))
        self.assertEqual(bot.estimated_margin,0.)

    def test_when_behind_known_goal_is_cleared(self):
        w=scenario([Piece(1,"white","rook",2760,1000)],white=(1600,200))
        bot=make_controller("red","lock")
        bot.control(observed(w))
        self.assertLess(bot.estimated_margin,0.)
        self.assertEqual(bot.plan.action,"clear_goal")

    def test_golden_overrides_every_variant(self):
        w=scenario([Piece(7,"red","pawn",720,1200),Piece(9,"red","king",2100,900)],
                   red=(1050,1200),white=(2800,250))
        view=observed(w)
        view.golden=True
        view.limit=60.
        for key in TACTICS:
            bot=make_controller("red",key)
            bot.control(view)
            self.assertEqual(bot.plan.action,"return")
            self.assertEqual(bot.plan.piece_ids,(7,))


if __name__=="__main__":
    unittest.main()
