"""Same causal predicates on board (one vector) and in CUDA evaluation (feature first)."""
import math


TIMES = (90., 99., 105., 108., 110.4, 112.5)
STEPS = tuple(round(t / .15) for t in TIMES)
FEATURES = (
    "seconds_left", "entry_score", "home_estimate", "visible_enemy", "phantom",
    "held_duration", "rival_home", "rival_away", "rival_x", "rival_flank",
    "rival_forward", "rival_speed", "home_visits", "away_visits",
    "home_dwell", "away_dwell", "raid_posterior", "guard_posterior", "switch_alert",
    "return_runs", "own_shift", "last_return_age",
)
TIMERS = {"timer%g" % t: t for t in TIMES}
GATES = ("static", *TIMERS, "depleted", "returns", "posterior",
         "logistic", "tree", "logistic_safe", "tree_safe", "lsm", "lsm_safe")


def validate(gate, weights):
    if gate not in GATES:
        raise ValueError(f"Unknown gate {gate}")
    name = gate.removesuffix("_safe")
    if name not in ("logistic", "tree", "lsm"):
        return
    try:
        if tuple(weights["features"]) != FEATURES:
            raise ValueError("Unexpected feature order")
        spec = weights[name]
        if name == "tree":
            good = (len(spec["features"]) == len(spec["thresholds"]) == 3 and
                    all(isinstance(f, int) and 0 <= f < len(FEATURES) for f in spec["features"]) and
                    all(math.isfinite(t) for t in spec["thresholds"]) and
                    len(spec["exits"]) == 4 and all(v in (0, 1) for v in spec["exits"]))
        else:
            models = [spec] if name == "logistic" else spec
            good = (name != "lsm" or tuple(weights["times"]) == TIMES and len(models) == len(TIMES))
            good = good and all(len(m["weights"]) == len(FEATURES) and
                                all(math.isfinite(v) for v in [*m["weights"], m["bias"]]) for m in models)
    except (IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid weights for {gate}") from exc
    if not good:
        raise ValueError(f"Invalid weights for {gate}")


def _score(model, x):
    return model["bias"] + sum(v*x[i] for i, v in enumerate(model["weights"]))


def _tree(tree, x):
    root, left, right = [x[i] > t for i, t in zip(tree["features"], tree["thresholds"])]
    a, b, c, d = map(bool, tree["exits"])
    return ((root == False) & (((left == False) & a) | (left & b))) | (
            root & (((right == False) & c) | (right & d)))


def trigger(gate, x, weights=None):
    """Validate the model at load. Caller enforces fresh track, held state and time grid."""
    left = x[0] * 30.
    if gate == "static":
        return left < 0.
    if gate in TIMERS:
        return abs(left - (120. - TIMERS[gate])) < .075
    depleted = x[2] < .05
    if gate == "depleted":
        return depleted & (left >= 10.)
    if gate == "returns":
        # Rival made deliveries, is back in its own half, and our bank looks small.
        return ((left >= 9.) & (x[8] > .5) & (x[19] >= .25) &
                (x[21] <= .4) & (x[2] < .20))
    if gate == "posterior":
        # Refuse to expose a bank to a likely raider. Ignore stale evidence on a switch.
        return ((left >= 9.) & (x[6] < .5) & (x[16] < .35) & (x[18] < .5) &
                (x[15] > .15) & (x[2] < .20))
    name = gate.removesuffix("_safe")
    cautious = name != gate
    if name == "lsm":
        take = left < 0.
        for t, model in zip(TIMES, weights["lsm"]):
            take = take | ((abs(left - (120.-t)) < .075) &
                           (_score(model, x) > (.08 if cautious else 0.)))
        return take
    if name == "logistic":
        take = _score(weights[name], x) > (.35 if cautious else 0.)
    elif name == "tree":
        take = _tree(weights[name], x)
    else:
        raise ValueError(gate)
    if cautious:
        take = take & (left >= 9.) & ((x[6] < .5) | depleted)
    return take
