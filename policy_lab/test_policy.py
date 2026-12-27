import unittest
import numpy as np

from arena import Piece, Car
from contact_model import Arena, Config
from policy_lab.controller import endpoint_candidates, ranked_strokes, Controller
from policy_lab.league import solve,matrix,OPENINGS


class TestPolicy(unittest.TestCase):
    def test_scatter_uses_all_four_faces_at_fixed_yaw(self):
        tokens=np.array([(1500,1000),(1600,1000),(1500,900)])
        for team in ("red","white"):
            choices=list(endpoint_candidates(tokens,team,Config(),"scatter"))
            self.assertEqual({choice[-2:] for choice in choices},{(0,1),(0,-1),(1,1),(1,-1)})
            for _,a,b,_,axis,sign in choices:
                self.assertEqual(a[1-axis],b[1-axis])
                self.assertGreater(sign*(b[axis]-a[axis]),0)

    def test_fourth_face_can_free_own_gate(self):
        scene=Arena()
        scene.cars["red"]=Car(150,1000)
        scene.pieces=[Piece(0,"white","rook",350,1000),Piece(1,"red","king",1500,1600)]
        plans=ranked_strokes(scene,"red",None,30)
        opts=[p for p in plans if p.action=="free_gate"]
        self.assertTrue(opts)
        self.assertGreater(opts[0].end[0],opts[0].start[0])
        self.assertEqual(opts[0].piece_ids,(0,))

    def test_stage_leaves_reversible_wall_approach(self):
        from policy_lab.staging import controlled_transfer
        flush=controlled_transfer(43.5)
        staged=controlled_transfer(400)
        self.assertLess(flush["behind_center_y"],150.)
        self.assertGreater(staged["behind_center_y"],150.)
        self.assertFalse(flush["legal_return"])
        self.assertTrue(staged["legal_return"])
        self.assertEqual((flush["red_score"],staged["red_score"]),(0,1))

    def test_foreign_piece_does_not_have_an_own_negative_score(self):
        scene=Arena()
        scene.cars["white"]=Car(2700,400)
        scene.pieces=[Piece(0,"red","king",1550,1000),Piece(1,"white","rook",1380,1000)]
        plan=ranked_strokes(scene,"red","direct",1)[0]
        self.assertEqual(plan.action,"return")
        self.assertEqual(set(plan.piece_ids),{0,1})

    def test_search_and_regulation_clock(self):
        world=Arena()
        world.pieces=[]
        del world.cars["white"]
        plan=ranked_strokes(world,"red")[0]
        self.assertEqual(plan.action,"search")
        command=Controller("red").control(world)
        self.assertEqual(len(command),2)

    def test_golden_prefers_fast_pawn_to_distant_king(self):
        w=Arena(golden=True)
        w.cars["red"]=Car(1050,1200)
        w.cars["white"]=Car(2800,250)
        w.pieces=[Piece(7,"red","pawn",720,1200),Piece(9,"red","king",2100,900)]
        plan=ranked_strokes(w,"red","raid",1)[0]
        self.assertEqual(plan.action,"return")
        self.assertEqual(plan.piece_ids,(7,))
        bot=Controller("red","raid")
        bot.control(w)
        self.assertEqual(bot.first_action,"return")

    def test_zero_sum_solver_and_pairing(self):
        row,col=solve([[1,-1],[-1,1]])
        np.testing.assert_allclose(row,[.5,.5])
        np.testing.assert_allclose(col,[.5,.5])
        data=[dict(red_opening=a,white_opening=b,red_score=i+1,white_score=j)
              for i,a in enumerate(OPENINGS) for j,b in enumerate(OPENINGS)]
        payoff=matrix(data)
        np.testing.assert_allclose(payoff,-payoff.T)
        self.assertEqual(payoff[0,1],-1)


if __name__=="__main__":
    unittest.main()
