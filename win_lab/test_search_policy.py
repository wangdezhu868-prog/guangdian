import unittest
from types import SimpleNamespace as NS

import numpy as np

from contact_model import Config
from policy_lab.controller import Stroke, scoring_weights
from win_lab.search_policy import (BeliefRollout, HORIZON, MAX_ACTIONS, MAX_DISKS, MAX_REPLIES,
                                    SearchController, bounded_pieces, reduce_matrix)


def scene():
    # Local track IDs and labels only. No external score or stationary board object.
    pieces=[
        NS(id=71,team="red",kind="king",x=1460.,y=958.),
        NS(id=23,team="white",kind="king",x=1500.,y=1040.),
        NS(id=29,team="unknown",kind="unknown",x=1500.,y=1150.),
        NS(id=101,team="red",kind="rook",x=1570.,y=930.),
        NS(id=11,team="white",kind="rook",x=1580.,y=1050.)
    ]
    return NS(config=Config(),time=8.,limit=120.,golden=False,pieces=pieces,
              cars={"red":NS(x=1000.,y=1500.),"white":NS(x=2100.,y=510.)})


class SearchTests(unittest.TestCase):
    def test_response_aggregation_really_changes_decisions(self):
        values=np.array([[10.,-1.],[2.,2.]])
        self.assertEqual(reduce_matrix(values,"mean").argmax(),0)
        self.assertEqual(reduce_matrix(values,"minimax").argmax(),1)

    def test_missing_opponent_leaks_no_position_and_does_not_consume_budget(self):
        view=scene()
        del view.cars["white"]
        player=SearchController("red")
        player.control(view)
        self.assertFalse(player.search_log)
        self.assertEqual(player.used_windows,set())
        with self.assertRaisesRegex(ValueError,"opponent"):
            player.decision(view)

    def test_two_windows_only_and_no_search_in_golden_round(self):
        view=scene()
        player=SearchController("red","geometry")
        for t in (8.,8.15,27.,57.,100.,101.):
            view.time=t
            player.control(view)
        self.assertEqual([r["window"] for r in player.search_log],["opening","ending"])
        view.golden=True
        view.time,view.limit=4.,60.
        extra=SearchController("red")
        extra.control(view)
        self.assertEqual(extra.search_log,[])

    def test_identical_candidates_for_proxy_mean_and_worst_and_bounded_physics(self):
        obs=scene()
        logs=[]
        for mode in ("geometry","mean","minimax"):
            c=SearchController("red",mode)
            c.decision(obs)
            logs.append(c.last_search)
        self.assertEqual(logs[0]["own"],logs[1]["own"])
        self.assertEqual(logs[0]["opponent"],logs[2]["opponent"])
        self.assertEqual(logs[0]["branches"],0)
        self.assertGreater(logs[1]["branches"],1)
        self.assertLessEqual(logs[1]["branches"],MAX_ACTIONS*MAX_REPLIES)
        self.assertEqual(logs[1]["matrix"],logs[2]["matrix"])
        self.assertEqual(logs[1]["observed"],len(obs.pieces))

    def test_independent_branches_and_only_observed_disks(self):
        obs=scene()
        pos=[(p.x,p.y) for p in obs.pieces]
        roller=BeliefRollout(obs,"red",obs.pieces)
        wait=Stroke("hold",[])
        move=Stroke("approach",[(1610.,975.)])
        a=roller.advance(move,wait)
        roller.advance(wait,move)
        b=roller.advance(move,wait)
        self.assertEqual([tuple(p) for p in roller.initial],pos)
        np.testing.assert_allclose(a,b,atol=1e-7)
        self.assertAlmostEqual(roller.world.time,HORIZON)
        self.assertEqual([(p.x,p.y) for p in obs.pieces],pos)
        self.assertEqual(len(roller.world.pieces),len(obs.pieces))
        own,opp=scoring_weights([obs.pieces[2]],"red")
        self.assertEqual(own[0],opp[0])
        self.assertGreater(own[0],0)

    def test_extra_tracks_cannot_increase_branch_budget(self):
        view=scene()
        view.pieces=[NS(id=i,x=400.+i*30,y=880.) for i in range(44)]
        self.assertEqual(len(bounded_pieces(view,"red")),MAX_DISKS)


if __name__=="__main__":
    unittest.main()
