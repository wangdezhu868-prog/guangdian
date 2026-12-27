import unittest

from analyze_frame import analyze
from arena import Arena, Car, Config, Piece
from perception import CameraModel, LocalObserver
from sweep_rollout import rollout


class FramePipelineTests(unittest.TestCase):
    def test_300mm_single_frame_scores_a_mixed_push_without_opponent_sighting(self):
        packet={"units":"mm","frame":"field","pieces":[
            {"id":1,"x":800,"y":970,"team":"red","kind":"rook"},
            {"id":2,"x":800,"y":1050,"team":"white","kind":"king"}]}
        result=analyze(packet,"red",(1250,1000),shortlist=3)
        self.assertEqual(result["car_size_mm"],[300,300])
        self.assertEqual(result["evaluation"],"pymunk_no_opponent_observed")
        stroke=result["candidates"][0]
        self.assertEqual(stroke["expected_own_delta"],5)
        self.assertEqual(stroke["expected_opp_delta"],0)
        self.assertEqual(set(stroke["rollout"]["moved_ids"]),{1,2})

    def test_stationary_rollout_carries_friendly_and_foreign_disks(self):
        scene = [dict(id=4, x=990., y=950., team="red", kind="rook"),
                 dict(id=5, x=940., y=1050., team="white", kind="king")]
        plan = dict(route=[[1200.,1000.],[333.5,1000.]], eta_s=4.)
        prediction = rollout(scene,"red",(1250.,1000.),(2800.,200.),plan,Config(),120.)
        self.assertEqual((prediction["own_delta"],prediction["opponent_delta"]),(5.,0.))
        self.assertEqual(set(prediction["moved_ids"]),{4,5})
        self.assertTrue(prediction["reached_endpoint"])

    def test_empty_view_returns_search_and_bounds_are_checked(self):
        packet = {"pieces":[],"frame":"field","units":"mm"}
        plan = analyze(packet,"red",(200,1800))
        self.assertEqual(plan["candidates"][0]["action"],"search")
        with self.assertRaises(ValueError):
            analyze(packet,"red",(25,1800))

    def test_local_observer_uses_frame_local_ids_and_cadence(self):
        world = Arena(golden=True)
        world.cars["red"] = Car(1000,1000)
        world.cars["white"] = Car(1850,1000)
        world.pieces = [Piece(76,"red","pawn",1500,1000), Piece(77,"white","rook",2000,1000)]
        cam = LocalObserver("red",model=CameraModel(position_sigma=0,pose_sigma=0,dropout=0,
                                                   unknown_kind=0,unknown_team=0))
        times = []
        for step in range(15):
            world.time = step*.15
            sensed = cam.observe(world)
            if cam.last_frame == world.time:
                times.append(world.time)
            self.assertEqual(len(sensed.pieces),1)
            self.assertNotEqual(sensed.pieces[0].id,76)
            self.assertEqual(sensed.pieces[0].kind,"pawn")
            self.assertEqual((sensed.limit,sensed.golden),(60,True))
        self.assertEqual(len(times), 11)


if __name__ == "__main__":
    unittest.main()
