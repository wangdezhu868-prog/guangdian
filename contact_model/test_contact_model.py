import math
import unittest
from dataclasses import replace

from arena import Car, Piece, RADIUS, WIDTH
from .engine import Arena, Config
from .verify_push import FACES, formation, trial


class TestPymunkArena(unittest.TestCase):
    def test_all_faces_keep_a_row_of_four(self):
        for face in FACES:
            result = trial(Config(),formation("four_abreast",6100),face,6100)
            self.assertEqual(result["retained"],4)
            self.assertLess(result["mean_side_drift_mm"],.3)
            self.assertTrue(result["stopped_at_target"])

    def test_tip_contact_can_release_a_disk(self):
        center = trial(Config(),[(-180,0)],FACES[0],6100)
        rim = trial(Config(),[(-180,175)],FACES[0],6100)
        self.assertEqual(center["retained"],1)
        self.assertEqual(rim["retained"],0)
        self.assertGreater(rim["mean_side_drift_mm"],5)

    def test_wall_stops_a_trapped_disk_and_locked_yaw(self):
        world = Arena()
        world.cars["red"] = Car(2000,1000)
        world.pieces = [Piece(0,"white","rook",2650,1000)]
        world.rebuild()
        for _ in range(35):
            world.step((600,0),(0,0))
        self.assertLessEqual(world.pieces[0].x+RADIUS,WIDTH+.2)
        self.assertGreaterEqual(world.pieces[0].x,WIDTH-RADIUS-1)
        self.assertAlmostEqual(world._cars[0].angle,0.)
        self.assertLess(abs(world.cars["red"].vx),1)
        self.assertEqual(world.score(),(0,0))  # Touching the far wall is on the goal boundary.

    def test_disk_stops_under_floor_friction_at_predicted_distance(self):
        world = Arena()
        world.pieces = [Piece(0,"red","pawn",1500,1000)]
        world.rebuild()
        world._pieces[0].velocity = (300,0)
        world.step((0,0),(0,0),.3)
        predicted_mm = 300**2/(2*9810*world.config.ground_mu)
        self.assertAlmostEqual(world.pieces[0].x-1500,predicted_mm,delta=2.)
        self.assertLess(world._pieces[0].velocity.length,.1)

    def test_end_whistle_allows_passive_motion_only(self):
        world = Arena()
        world.pieces = [Piece(0,"red","rook",375,1000)]
        world.rebuild()
        world._pieces[0].velocity = (-400,0)
        world.time = world.limit-.001
        world.step((0,0),(0,0))
        end_x = world.pieces[0].x
        self.assertTrue(world.finished)
        self.assertEqual(world.score(),(5,0))
        self.assertLess(end_x,366.5)
        self.assertLess(world._pieces[0].velocity.length,1.)
        world.step((500,0),(0,0))
        self.assertEqual(world.pieces[0].x,end_x)

    def test_golden_and_simultaneous_completion(self):
        world = Arena(golden=True)
        world.pieces = [Piece(1,"red","pawn",367,1000),Piece(2,"white","rook",2633,1000)]
        world.rebuild()
        world._pieces[0].velocity = (-300,0)
        world._pieces[1].velocity = (300,0)
        world.step((0,0),(0,0))
        self.assertEqual(world.golden_event,("red","white"))
        self.assertLess(world.time,world.config.dt)

    def test_invalid_params_and_commands(self):
        with self.assertRaises(ValueError):
            replace(Config(),car_width=301)
        with self.assertRaises(ValueError):
            replace(Config(),plate_mu=-1)
        with self.assertRaises(ValueError):
            Arena().step((0,math.nan),(0,0))

    def test_omitted_opponent_does_not_block_camera_rollout(self):
        world = Arena()
        world.cars = {"red":Car(500,1000),"white":Car(1050,1000)}
        world.pieces = []
        world.rebuild()
        world.ignore_car("white")
        for _ in range(24):
            world.step((350,0),(0,0))
        self.assertGreater(world.cars["red"].x,world.cars["white"].x+300)
        self.assertTrue(world.pieces_settled())


if __name__=="__main__":
    unittest.main()
