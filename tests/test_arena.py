import math
import unittest

from arena import Arena, Car, Config, COUNTS, HEIGHT, Piece, RADIUS, STARTS, TEAMS, WIDTH, in_goal, play_match


STOP = (0.0, 0.0)


class RuleTests(unittest.TestCase):
    def test_legal_random_setups_and_paired_seed(self):
        for seed in range(30):
            board, pair = Arena(seed), Arena(seed, mirror=True)
            self.assertEqual(board.score(), (0, 0))
            for team in TEAMS:
                own = [p for p in board.pieces if p.team == team]
                self.assertEqual({k: sum(p.kind == k for p in own) for k in COUNTS}, COUNTS)
                self.assertEqual(sum(p.value for p in own), 45)
            for i, (p, q) in enumerate(zip(board.pieces, pair.pieces)):
                self.assertLessEqual(1200 + RADIUS, p.x)
                self.assertLessEqual(p.x, 1800 - RADIUS)
                self.assertLessEqual(700 + RADIUS, p.y)
                self.assertLessEqual(p.y, 1300 - RADIUS)
                self.assertEqual(p.kind, q.kind)
                self.assertNotEqual(p.team, q.team)
                self.assertAlmostEqual(p.x + q.x, WIDTH)
                self.assertAlmostEqual(p.y + q.y, HEIGHT)
                for r in board.pieces[:i]:
                    self.assertGreaterEqual(math.hypot(p.x - r.x, p.y - r.y), 2 * RADIUS)

    def test_live_goal_score_ignores_opposing_ink_and_stacks(self):
        a = Arena()
        a.pieces = [Piece(0, 'red', 'king', 200, 1000),
                    Piece(1, 'white', 'rook', 200, 1050),
                    Piece(2, 'red', 'horse', 300, 1000, False),
                    Piece(3, 'white', 'advisor', 2750, 1100),
                    Piece(4, 'red', 'pawn', 366.5, 1020)]
        self.assertEqual(a.score(), (10, 2))
        a.pieces[0].x = 450
        self.assertEqual(a.score(), (0, 2))
        a.penalties['red'] = 5
        self.assertEqual(a.score(), (-5, 2))
        self.assertFalse(in_goal(200, 733.5, 'red'))
        self.assertTrue(in_goal(200, 733.501, 'red'))
        self.assertFalse(in_goal(2966.5, 1000, 'white'))

    def test_golden_first_entry_and_simultaneous_entry(self):
        a = Arena(golden=True)
        a.cars = {'red': Car(544, 1000), 'white': Car(2456, 1000)}
        a.pieces = [Piece(0, 'red', 'king', 389, 1000), Piece(1, 'white', 'pawn', 2611, 1000)]
        a.step((-650, 0), (650, 0), dt=1)
        self.assertTrue(a.finished)
        self.assertLess(a.time, 1)
        self.assertEqual(a.golden_event, TEAMS)
        a = Arena(golden=True)
        a.cars['red'] = Car(544, 1000)
        a.pieces = [Piece(0, 'red', 'rook', 389, 1000)]
        a.step((-650, 0), STOP, dt=1)
        self.assertEqual(a.golden_event, ('red',))
        self.assertEqual(a.score(), (5, 0))

    def test_final_clock_and_golden_mass_procedure(self):
        a = Arena()
        a.time = 119.98
        a.step((500, 0), STOP, dt=1)
        frozen = a.snapshot()
        a.step((500, 0), STOP, dt=10)
        self.assertEqual(a.time, 120)
        self.assertEqual(a.snapshot(), frozen)
        idle = lambda team: lambda arena: STOP
        cfg = Config(dt=5)
        match = play_match(idle, idle, config=cfg, masses=(2.2, 2.0))
        self.assertEqual((match['winner'], match['reason']), ('white', 'inspection_mass'))
        self.assertEqual([r['time'] for r in match['periods']], [120, 60])
        self.assertNotEqual(match['periods'][0]['seed'], match['periods'][1]['seed'])
        match = play_match(idle, idle, config=cfg)
        self.assertEqual((match['winner'], match['reason']), (None, 'inspection_masses_required'))
        match = play_match(idle, idle, config=cfg, masses=(2.1, 2.1), max_overtimes=2)
        self.assertIsNone(match['winner'])
        self.assertEqual(len(match['periods']), 3)


class MotionTests(unittest.TestCase):
    def test_four_faces_push_both_colors_as_a_chain(self):
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            a = Arena()
            a.cars['red'] = Car(1500, 1000)
            a.pieces = [Piece(i, TEAMS[i % 2], 'pawn', 1500 + d * dx, 1000 + d * dy)
                        for i, d in enumerate([154, 222, 290])]
            a.step((320 * dx, 320 * dy), STOP, dt=0.5)
            for i, p in enumerate(a.pieces):
                displacement = (p.x - 1500) * dx + (p.y - 1000) * dy
                self.assertGreater(displacement, [154, 222, 290][i] + 100)
            sep = math.hypot(a.pieces[0].x - a.pieces[1].x, a.pieces[0].y - a.pieces[1].y)
            self.assertGreater(sep, 2 * RADIUS - 0.2)

    def test_wall_blocks_pinned_disk_and_a_single_stalled_car_stays(self):
        a = Arena(config=Config(mutual_stall_seconds=0.3))
        a.cars['red'] = Car(190, 1000)
        a.pieces = [Piece(0, 'red', 'pawn', 35, 1000)]
        for _ in range(20):
            a.step((-400, 0), STOP)
        self.assertGreaterEqual(a.pieces[0].x, RADIUS)
        self.assertGreaterEqual(a.cars['red'].x - 120, a.pieces[0].x + RADIUS - 1.1)
        self.assertEqual(a.resets, 0)

    def test_dense_chain_cannot_penetrate_parked_opponent(self):
        a = Arena()
        a.cars = {'red': Car(1050, 1000), 'white': Car(1800, 1000)}
        a.pieces = [Piece(i, 'red', 'pawn', 1300 + i*67, 1000) for i in range(6)]
        for _ in range(20):
            a.step((600, 0), STOP)
            for i, p in enumerate(a.pieces):
                for car in a.cars.values():
                    gap = math.hypot(max(0, abs(p.x - car.x) - 120), max(0, abs(p.y - car.y) - 120))
                    self.assertGreaterEqual(gap, RADIUS - 1.001)
                for q in a.pieces[:i]:
                    self.assertGreaterEqual(math.hypot(p.x-q.x, p.y-q.y), 2*RADIUS - 1.001)

    def test_mutual_jam_resets_only_cars_and_stops_no_game_time(self):
        a = Arena(config=Config(mutual_stall_seconds=0.3))
        a.cars = {'red': Car(880, 350), 'white': Car(1120, 350)}
        piece_positions = [(p.x, p.y) for p in a.pieces]
        a.step((500, 0), (-500, 0))
        a.step((500, 0), (-500, 0))
        self.assertEqual(a.time, 0.3)
        self.assertEqual(a.resets, 1)
        self.assertEqual(a.cars['red'], Car(*STARTS['red']))
        self.assertEqual(a.cars['white'], Car(*STARTS['white']))
        self.assertEqual(piece_positions, [(p.x, p.y) for p in a.pieces])

    def test_velocity_limit_and_no_pushing_parked_opponent(self):
        a = Arena()
        a.pieces = []
        a.cars['red'] = Car(800, 1000)
        a.cars['white'] = Car(1200, 1000)
        a.step((10000, 0), STOP, dt=2)
        self.assertAlmostEqual(a.cars['red'].x, 960)
        self.assertEqual(a.cars['white'], Car(1200, 1000))
        a.step((10000, 10000), STOP)
        self.assertLessEqual(math.hypot(a.cars['red'].vx, a.cars['red'].vy), a.config.max_speed + 1e-8)


if __name__ == '__main__':
    unittest.main()
