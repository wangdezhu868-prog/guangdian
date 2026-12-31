from arena import Piece
from win_lab.endgame import LastThirty, bucket
from win_lab.test_tactics import observed, scenario


def test_one_decision_uses_recent_goal_memory_even_after_leaving_goal():
    w = scenario([Piece(1, "red", "rook", 190, 1000)])
    choices = {"ahead": "sweep", "behind": "poach", "level": "direct"}
    controller = LastThirty("red", "table", choices)
    controller.control(observed(w, time=85.))
    assert controller.chosen is None
    controller.control(observed(w, [], time=90.))
    assert controller.chosen == "sweep"
    assert bucket(controller.estimate) == "ahead"
    controller.control(observed(w, [], time=115.))
    assert controller.chosen == "sweep"


def test_direct_continuation_preserves_route_and_golden_uses_first_score():
    w = scenario([Piece(1, "red", "pawn", 720, 1200)], red=(1050, 1200))
    direct = LastThirty("red", "direct")
    direct.control(observed(w, time=89.9))
    direct.control(observed(w, time=90.))
    assert direct.active is direct.early
    assert direct.chosen == "direct"
    golden = observed(w, time=5.)
    golden.golden, golden.limit = True, 60.
    policy = LastThirty("red", "sweep")
    policy.control(golden)
    assert policy.chosen is None
    assert policy.plan.action == "return"
