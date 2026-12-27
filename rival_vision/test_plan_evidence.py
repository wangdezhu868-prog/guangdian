"""NumPy planner checks plus one isolated CPU ONNX end-to-end test."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import plan_evidence as a
from .policy_trace import PolicyTrace
from .policy_use import receipt


@pytest.mark.parametrize("team,feasible,blocked,scatter", [("white", 2, 14, 12), ("red", 16, 0, 0)])
def test_archived_search_reproduces_digest_and_every_call(team, feasible, blocked, scatter):
    folder = Path(__file__).resolve().parent/"results"/"consumption"
    raw = (folder/f"plan_{team}.json").read_bytes()
    saved = json.loads((folder/f"plan_{team}_audit.json").read_text(encoding="utf8"))
    assert saved["input_sha256"] == sha256(raw).hexdigest()
    record = json.loads(raw.decode("utf-8-sig"))
    assert record["team"] == team and record["source"] == "synthetic"
    assert record["session_sha256"] == "3af6f2c1d047d399bcb9243aeb39b03490ebfcb569a61e3e846b8bfe8e09fee3"
    run = a.audit(record)
    assert saved["runs"] == [run]
    counts, calls = run["counts"], run["calls"]
    assert counts["calls"] == counts["feasible_without"] == len(calls) == 16
    assert counts["feasible"] == feasible and counts["opponent_valid_for_search"] == 14
    assert counts["difference"].get("only_without_opponent", 0) == blocked
    assert counts["difference"]["same_route_and_score"] == 16-blocked
    assert sum(c["blocked_segments"] == [3] for c in calls) == blocked
    assert sum(c["proposed_skill"] == 9 for c in calls) == scatter
    assert all(c["active_skill"] == 0 for c in calls)
    assert counts["carried_blitz"] == counts["local_detour"] == run["sent_frames"] == 0


class Board:
    """One saved belief slot on an open horizontal return. No detector, actor, or simulator."""
    def __init__(self, side=0):
        self.skills = a.SkillLibraryCPU(side)
        self.head = SimpleNamespace(sess=object(), step=lambda:None)
        self.bot = SimpleNamespace(skills=self.skills, onnx_single=self.head, mode_kind="onnx",
                                   name="test", tick_count=0, golden=True, _last_skill=10)
        self.clock = 0
        self.trace = PolicyTrace(lambda:self.clock, trace_plan=True)
        self.trace.reset()
        self.tracks = np.zeros((32, 9), np.float32)
        self.tracks[:, 4] = -1
        self.tracks[9] = [1100. if side == 0 else 1900., 1000., side, 2., 0., 1., 0., 2., 0.]

    def call(self, now=.15, *, opponent=None, age=0., switch=False, fail=False):
        self.clock = round(now*1e9)
        xy = [-1., -1.] if opponent is None else list(opponent)
        car = np.array([1450.+self.skills.side*100, 1000., *xy, 0., 0., int(opponent is not None)],
                       np.float32)
        kin = np.array([*xy, 0., 0., 99. if opponent is None else age, 0., 0., 0.], np.float32)
        def invoke():
            self.skills.evaluate(car, self.tracks, np.zeros(16, np.float32), kin, now, golden=True)
            if fail:
                raise RuntimeError("aborted after search")
            x, y = self.skills.execute(car, kin, now, 10, switch)
            return dict(vx_m_s=x, vy_m_s=y)
        ex = self.trace.observe(self.bot, invoke)["policy_execution"]
        self.bot.tick_count += 1
        return ex


@pytest.mark.parametrize("side,x", [(0, 800), (1, 2200)])
def test_push_corridor_reopens_only_when_occupancy_removed(side, x):
    board = Board(side)
    ex = board.call(opponent=[x, 1000])
    saved = deepcopy(ex)
    result = a.compare_call(ex, a.SkillLibraryCPU(side))
    assert ex == saved
    assert result["active_belief_slots"] == [9]
    assert result["difference"] == "only_without_opponent"
    assert result["blocked_segments"] == [3]
    assert result["recorded_best"] is result["score_delta_without_minus_with"] is None
    assert result["without_opponent"]["score"] > 0.
    assert result["active_skill"] == -1 and result["waypoint_mm"] is None
    assert result["without_opponent"] == Board(side).call()["plan"]["best"]


def test_unblocked_but_risk_changes_score_and_outdated_memory_does_not():
    score = a.compare_call(Board().call(opponent=[800., 1400.]), a.SkillLibraryCPU(0))
    assert score["blocked_segments"] == []
    assert score["difference"] == "same_route_different_score"
    assert score["score_delta_without_minus_with"] > 0
    old = a.compare_call(Board().call(opponent=[800., 1000.], age=2.), a.SkillLibraryCPU(0))
    assert old["recorded_best"] == old["without_opponent"] and old["blocked_segments"] is None
    assert not old["opponent_valid_for_search"]


def test_continued_blocked_route_is_not_necessarily_past_deadline():
    board, offline = Board(), a.SkillLibraryCPU(0)
    first = a.compare_call(board.call(), offline)
    assert first["route"] == "committed" and first["active_skill"] == 10
    assert first["waypoint_mm"] == first["fresh_blitz_waypoint_mm"]
    hit = board.call(.3, opponent=[800., 1000.])
    # Infeasible slots retain old array contents internally. Do not export them as candidates.
    assert np.any(board.skills.best_route[10]) and hit["plan"]["best"] is None
    carry = a.compare_call(hit, offline)
    assert carry["carried_blitz"] and carry["carried_without_current_candidate"]
    assert carry["carried_with_blocked_segment"] and carry["remaining_blitz_blocked_segments"] == [3]
    assert not carry["carried_past_deadline"] and carry["waypoint_differs"] is None
    end = a.compare_call(board.call(first["active_deadline_s"], opponent=[800., 1000.]), offline)
    assert end["previous_blitz_deadline_passed"] and not end["carried_past_deadline"]
    assert end["waypoint_mm"] is None and end["route"] == "inactive"


def test_moved_belief_changes_fresh_waypoint_and_push_not_actual_commit():
    board, offline = Board(), a.SkillLibraryCPU(0)
    first = board.call()
    prior = a.compare_call(first, offline)
    board.tracks[9, 0] = 930.
    shifted = a.compare_call(board.call(.3), offline)
    assert first["plan"]["tracks"][9][0] == 1100.
    assert shifted["carried_blitz"] and shifted["waypoint_differs"] and shifted["push_segment_differs"]
    assert shifted["waypoint_mm"] == prior["waypoint_mm"]
    changed = a.compare_call(board.call(.45, switch=True), offline)
    assert not changed["carried_blitz"] and not changed["waypoint_differs"]
    assert changed["waypoint_mm"] == shifted["fresh_blitz_waypoint_mm"]


def test_unavailable_near_end_and_instance_restored_after_error():
    board = Board()
    with pytest.raises(RuntimeError, match="aborted"):
        board.call(fail=True)
    assert "evaluate" not in vars(board.skills) and "execute" not in vars(board.skills)
    last = a.compare_call(board.call(59.9), a.SkillLibraryCPU(0))
    assert last["difference"] == "neither_feasible"
    assert "evaluate" not in vars(board.skills) and "execute" not in vars(board.skills)


@pytest.mark.parametrize("fault", ["score", "tracks", "kin", "prior", "chosen", "after", "remaining"])
def test_corrupt_planning_or_execution_rejected(fault):
    ex = Board().call()
    plan = ex["plan"]
    if fault == "score":
        plan["evaluated"]["score"] += 1.
    elif fault == "tracks":
        plan["tracks"][9][5] = 0.
    elif fault == "kin":
        plan["opp_kin"][0] = 99.
    elif fault == "prior":
        plan["before"]["phase"] = 1
    elif fault == "chosen":
        plan["chosen"] = None
    elif fault == "after":
        plan["after"]["meta"][1] += .1
    else:
        ex["route_input"]["remaining_mm"][0][0] += 1.
    with pytest.raises(ValueError):
        a.compare_call(ex, a.SkillLibraryCPU(0))


def test_live_archive_joins_same_frame_and_clears_routes_on_reset():
    ms = 10**6
    board = Board()
    rows = []
    for t in (150, 300, 450, 600, 750):
        tick = t*ms
        if t in (450, 750):
            rows.append(dict(tick_ns=tick, done_ns=tick, observation=None, ages_s=None,
                             reason="end" if t == 750 else "pose_timeout", action="stop",
                             policy_use=None, policy_execution=None))
            continue
        if t == 600:
            board.skills.reset()
            board.bot.tick_count = 0
            board.trace.reset()
        xy = [800., 1000.] if t == 300 else None
        ex = board.call(t/1000, opponent=xy)
        pair = dict(front=tick-100*ms, rear=tick-100*ms)
        fix = dict(cameras=["front"], xy=xy, velocity=[0., 0.], time_s=.2) if xy else None
        obs = dict(exposure_ns=pair, ready_ns=tick-10*ms, fix=fix)
        cam, hit = receipt(pair, obs["ready_ns"], tick, fix)
        rows.append(dict(tick_ns=tick, done_ns=tick, observation=obs,
                         policy_use=dict(camera=cam, fix=hit), policy_execution=ex,
                         ages_s=dict(camera=.1), action="gold_blitz", reason=None))
    record = dict(rows=rows, start_ns=0, deadline_ns=60*10**9, source="synthetic", team="red",
                  golden=True, timed_gold=False, clock="synthetic_ns", shadow_only=True,
                  sent_frames=0, fresh=3, fixes=1, policy_trace_version=1, policy_execution_version=1,
                  route_trace_version=1, plan_trace_version=1)
    out = a.audit(json.loads(json.dumps(record, allow_nan=False)))
    first, second, reset = out["calls"]
    assert second["fix_age_ms"] == 100 and second["visual_evidence"] == "confirmed"
    assert reset["fix_age_ms"] is None and reset["epoch"] != first["epoch"]
    assert out["counts"]["carried_without_current_candidate"] == 1
    assert out["counts"]["difference"]["only_without_opponent"] == 1
    assert out["scope"] == "shadow_no_gates" and out["sent_frames"] == 0
    with pytest.raises(ValueError):
        a.audit(dict(record, plan_trace_version=None))
    rows[1]["policy_execution"]["plan"]["now_s"] += .000001
    with pytest.raises(ValueError):
        a.audit(record)


def test_inference_paired_board_identical_requests_and_heartbeats():
    import cv2
    from . import plan_record
    cv2.setNumThreads(1)
    with plan_record.loop.models() as models:
        base = plan_record.demo(models, "white", trace_plan=False)
        traced = plan_record.demo(models, "white")
    assert "plan_trace_version" not in base and traced["plan_trace_version"] == 1
    assert base["session_sha256"] == traced["session_sha256"]
    for x, y in zip(base["rows"], traced["rows"], strict=True):
        assert x == {k:v for k,v in y.items() if k != "policy_execution"}
    assert all(base[k] == traced[k] for k in ("heartbeat", "heartbeat_ready"))
    data = a.audit(json.loads(json.dumps(traced, allow_nan=False)))
    assert data["counts"]["opponent_valid_for_search"] > 0
    assert any(c["active_belief_slots"] for c in data["calls"])
    assert data["counts"]["calls"] == traced["policy_usage"]["calls"]
    assert data["sent_frames"] == 0
