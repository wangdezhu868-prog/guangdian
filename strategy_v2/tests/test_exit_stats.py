"""Synthetic first-trigger decisions. No match simulation or trained policies."""
import json

import pytest

from strategy_v2.exit_stats import summarize


@pytest.fixture()
def trial(tmp_path):
    # Opponent -> layout -> red, white. Games 2 and 7 lose their matched color.
    meta = dict(times=[90., 105.], opponents=["guard", "runner"], first_seed=18,
                layouts=2, dr=False, features=["rival_home", "rival_away"])
    baseline = [0, 0, 1, 1, .5, 1, -1, 1]
    early = [1, 1, 1, -1, .5, 0, -1, 1]
    late = [0, 0, 0, 1, .5, 1, -1, 0]
    pts = [baseline, early, late]
    score = [[[4, 0] if p == 1 else [0, 4] if p == 0 else [0, 0]
              for p in row] for row in pts]
    # Decisive gold games, including one win converted to a loss in regulation.
    score[0][5] = [2, 2]
    score[1][1] = [0, 0]
    risk = [[[0, 0, 0] for _ in range(8)] for _ in pts]
    risk[0][0], risk[1][1], risk[1][3] = [1, 0, 0], [0, 4, 2], [9, 9, 9]
    raw = dict(points=pts, score=score, risk=risk, before=[[[4, 2]] * 8, [[4, 0]] * 8],
               eligible=[[1] * 8, [0, 1, 1, 1, 1, 1, 1, 1]],
               features=[[[1, 0]] * 8, [[0, 1]] * 8],
               reached=[[0] * 8, [1] * 8, [0] * 8], cleared=[[0] * 8, [1, 0] * 4, [0] * 8])
    decisions = dict(gate=[1, 1, 2, 1, 0, 1, 0, 2], static=[0] * 8)
    for name, data in (("manifest", meta), ("outcomes", raw), ("decisions", decisions)):
        (tmp_path / f"{name}.json").write_text(json.dumps(data), "utf8")
    return tmp_path


def test_paired_exits_match_colors_and_resample_layouts(trial):
    report = summarize(trial)
    json.dumps(report, allow_nan=False)
    gate = report["arms"]["gate"]
    assert (gate["valid"], gate["invalid"]) == (6, 2)
    assert (gate["reg_wins"], gate["reg_losses"], gate["reg_ties"]) == (1, 3, 2)
    assert (gate["gold_games"], gate["gold_wins"], gate["gold_pending"]) == (2, 1, 1)
    assert (gate["wins"], gate["losses"], gate["ties"]) == (2, 3, 1)
    assert (gate["win_pct"], gate["pct"]) == (33.33, 41.67)
    assert gate["contact_counts"] == [0, 4, 2] and gate["contact_games"] == 1
    paired = report["paired_vs_baseline"]["gate"]
    assert paired["dropped_unpaired"] == 2 and paired["invalid_disagreements"] == 1
    assert paired["improved"] == 2 and paired["worse"] == 1 and paired["net_points"] == 1
    assert paired["common_games"] == 4 and paired["common_layouts"] == 1
    assert paired["diff_pp"] == 25 and paired["ci95"] == [25., 25.]
    assert paired["regulation"]["diff_pp"] == 25
    assert paired["by_opponent"]["guard"]["diff_pp"] == 100
    assert paired["by_opponent"]["guard"]["regulation"]["diff_pp"] == 75
    assert paired["by_opponent"]["runner"]["diff_pp"] == -50


def test_exit_subgroups_are_descriptive_on_selected_games(trial):
    arms = summarize(trial)["arms"]
    assert arms["static"]["exits"] == 0 and arms["static"]["exit"]["pct"] is None
    gate = arms["gate"]
    assert gate["exits"] == 6 and gate["exit"]["valid"] == 5
    assert gate["exit"]["reached"] == 3 and gate["exit"]["cleared"] == 1
    assert gate["exit"]["before_sum"] == [20, 6] and gate["exit"]["after_sum"] == [4, 12]
    assert gate["exit"]["rival_down"] == 2 and gate["exit"]["lost_home"] == 4
    vs = gate["exit"]["vs_static"]
    assert vs["games"] == 5 and vs["net_points"] == -1
    assert vs["score_delta_sum"] == [-6, 2] and vs["static_contact_games"] == 1
    assert gate["by_opponent"]["runner"]["exits"] == 2
    assert gate["by_time"]["105.0"] == gate["by_position"]["at_rival_goal"]
    assert gate["by_position"]["at_our_goal"]["exits"] == 4
    assert gate["by_position"]["other"]["valid"] == 0
    assert gate["by_true_margin"]["ahead"]["valid"] == 5


def test_diagnose_ineligible_drift_and_inconsistent_gold(trial):
    path = trial / "outcomes.json"
    data = json.loads(path.read_text("utf8"))
    data["points"][2][0], data["score"][2][0] = 1, [3, 0]
    data["points"][2][4] = 1
    path.write_text(json.dumps(data), "utf8")
    diagnostics = summarize(trial)["diagnostics"]
    assert diagnostics == dict(ineligible_rows=1, ineligible_points_mismatch=1,
                               ineligible_score_mismatch=1, ineligible_contact_mismatch=1,
                               inconsistent_gold_games=1)


def test_no_valid_games_still_serializes(trial):
    path = trial / "outcomes.json"
    data = json.loads(path.read_text("utf8"))
    data["points"] = [[-1] * 8] * 3
    path.write_text(json.dumps(data), "utf8")
    report = summarize(trial)
    json.dumps(report, allow_nan=False)
    assert report["arms"]["gate"]["pct"] is None
    assert report["paired_vs_baseline"]["gate"]["ci95"] is None


@pytest.mark.parametrize("file,key,value,error", [
    ("decisions", "gate", 2, "Ineligible"),
    ("decisions", "gate", 3, "decision indices"),
    ("decisions", "static", 1, "decision indices"),
    ("outcomes", "points", [0] * 8, "decisive regulation"),
    ("outcomes", "eligible", [1] * 7, "length"),
])
def test_reject_corrupt_trial(trial, file, key, value, error):
    path = trial / (file + ".json")
    data = json.loads(path.read_text("utf8"))
    data[key][0] = value
    path.write_text(json.dumps(data), "utf8")
    with pytest.raises(ValueError, match=error):
        summarize(trial)
