import unittest

from arena import Arena
from strategy import Controller, OTHER, rank_sweeps, segment_intersects_box


def piece(i,x,y,team,kind):
    return dict(id=i,x=x,y=y,team=team,kind=kind)


class SweepTests(unittest.TestCase):
    def test_mixed_sweep_carries_both_camps_without_own_goal_penalty(self):
        scene=[piece(1,1450,1000,"red","king"),piece(2,1450,1072,"white","rook")]
        plan=rank_sweeps(scene,"red",(1600,1000),top=1)[0]
        self.assertEqual(plan["action"],"collect")
        self.assertEqual(set(plan["piece_ids"]),{1,2})
        self.assertEqual(plan["expected_own_delta"],10.)
        self.assertEqual(plan["expected_opp_delta"],0.)

    def test_raid_only_scores_by_ejecting_enemy_piece(self):
        piece_in_goal=piece(0,2800,1000,"white","king")
        plan=rank_sweeps([piece_in_goal],"red",(1600,1000),mode="raid")[0]
        self.assertEqual(plan["action"],"clear")
        self.assertEqual(plan["expected_opp_delta"],-10.)
        self.assertEqual(plan["expected_own_delta"],0.)
        piece_in_goal["x"]=1250
        plan=rank_sweeps([piece_in_goal],"red",(1600,1000),mode="raid")[0]
        self.assertEqual(plan["action"],"raid_empty")
        self.assertEqual(plan["expected_opp_delta"],0.)

    def test_unknown_piece_remains_in_sweep(self):
        p=piece(0,1450,1000,"unknown","unknown")
        plan=rank_sweeps([p],"red",(1800,1000),top=1)[0]
        self.assertIn(0,plan["piece_ids"])
        self.assertAlmostEqual(plan["expected_own_delta"],.5*45/16,places=3)

    def test_both_teams_have_four_face_commands_and_strict_time_budget(self):
        for team, x in (("red",1600),("white",1400)):
            scene=[piece(0,1500,1000,team,"rook")]
            plan=rank_sweeps(scene,team,(x,1000),top=1)[0]
            self.assertEqual(plan["expected_own_delta"],5.)
            self.assertEqual(plan["push_end"][1],plan["push_start"][1])
            self.assertEqual(plan["push_end"][0]>plan["push_start"][0],team=="white")
            end=rank_sweeps(scene,team,(x,1000),remaining=.01)[0]
            self.assertEqual(end["action"],"observe")

    def test_opponent_in_push_lane_excludes_unsafe_stroke(self):
        scene=[piece(0,1450,1000,"red","king")]
        plan=rank_sweeps(scene,"red",(1850,1000),(900,1000),top=1)[0]
        if plan["push_start"]:
            self.assertFalse(segment_intersects_box(plan["push_start"],plan["push_end"],
                                                    (650,750),(1150,1250)))

    def test_search_on_empty_then_replan_when_visible(self):
        arena=Arena(8)
        disks=arena.pieces
        arena.pieces=[]
        c=Controller("red","rush")
        self.assertNotEqual(c.control(arena),(0.,0.))
        self.assertEqual(c.plan["action"],"search")
        arena.pieces=disks
        c.control(arena)
        self.assertEqual(c.plan["action"],"collect")

    def test_final_goal_state_matches_untouched_single_king_rollout(self):
        for team in OTHER:
            a=Arena()
            p=next(p for p in a.pieces if p.team==team and p.kind=="king")
            p.x,p.y=1500.,1000.
            a.pieces=[p]
            c=Controller(team)
            for _ in range(70):
                v=c.control(a)
                a.step(v if team=="red" else (0.,0.),v if team=="white" else (0.,0.))
            self.assertEqual(a.score()[0 if team=="red" else 1],10)


if __name__=="__main__":
    unittest.main()
