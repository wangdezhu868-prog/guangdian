"""Strategies available to the local replay and neural-camera match."""
import json
from pathlib import Path

from win_lab.endgame import ARMS, LastThirty
from win_lab.search_policy import MODES, SearchController
from win_lab.tactics import BASELINES, TACTICS, make_controller


LATE = tuple("late_" + arm for arm in (*ARMS[1:], "table"))
POLICIES = BASELINES + TACTICS + MODES + LATE


def player(team, policy):
    if policy in MODES:
        return SearchController(team, policy)
    if policy in LATE:
        continuation = policy.removeprefix("late_")
        table = None
        if continuation == "table":
            result = Path(__file__).with_name("results") / "endgame.json"
            table = json.loads(result.read_text(encoding="utf8"))["table"]
        return LastThirty(team, continuation, table)
    return make_controller(team, policy)
