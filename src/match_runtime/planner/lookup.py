"""Small deployment table for the nine archived, 294 mm plate forecasts.

The only exported fields are first-exposure centres and the predicted binary
entry masks from rival_vision.plate_lookup.library. No trial outcomes, colours,
scores or simulator imports are required at inference with the exported file.
"""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from strategy_v2 import mini_lane as lane


TABLE = Path(__file__).with_name("plate_bank.json")
RADIUS = 33.5


def _extract():
    from rival_vision import plate_lookup
    if plate_lookup.p.LANES != lane.LANES or plate_lookup.p.memory.RADIUS != RADIUS:
        raise ValueError("plate lookup geometry changed")
    return dict(schema=1, labels=list(lane.LANES), radius=RADIUS,
                source_sha256=sha256(plate_lookup.p.OUT.read_bytes()).hexdigest(),
                templates=[[name, xy.tolist(), masks.tolist()] for name, xy, masks in plate_lookup.library()])


@lru_cache(maxsize=1)
def bank():
    data = json.loads(TABLE.read_bytes()) if TABLE.is_file() else _extract()
    if (data["schema"] != 1 or data["labels"] != list(lane.LANES) or data["radius"] != RADIUS
            or len(data["templates"]) != 13):
        raise ValueError("invalid plate bank")
    templates = []
    for name, xy, mask in data["templates"]:
        xy = np.asarray(xy, dtype=float)
        mask = np.asarray(mask)
        if (xy.shape != (len(xy), 2) or not 1 <= len(xy) <= 32 or not np.isfinite(xy).all()
                or mask.shape != (len(lane.LANES), len(xy)) or not np.isin(mask, (0, 1)).all()):
            raise ValueError(f"bad plate template {name}")
        xy.flags.writeable = False
        mask.flags.writeable = False
        templates.append((name, xy, mask))
    return tuple(templates)


def query(x, side, items):
    """mini_lane.normalized and plate_lookup.query with zero off-colour credit.

    Keep off-colour pieces in the one-to-one geometry assignment. Mirror the
    X coordinate and colour for white while retaining field Y and lane order.
    """
    points = np.asarray(items, dtype=float)
    if side not in (0, 1) or points.shape != (len(points), 4) or not 1 <= len(points) <= 32:
        raise ValueError("expected a visible cluster")
    xy = points[:, :2].copy()
    xy[:, 0] = 1500. + (xy[:, 0] - float(x)) * (1 - 2 * int(side))
    own = (points[:, 2] == side) & np.isin(points[:, 3], tuple(lane.KIND))
    votes = np.where(own, points[:, 3], 0).astype(np.int64)
    best = float("inf")
    result = None
    for name, prior, masks in bank():
        cost = cdist(prior, xy)
        a, b = linear_sum_assignment(np.minimum(cost, RADIUS))
        ok = cost[a, b] < RADIUS
        a, b = a[ok], b[ok]
        loss = cost[a, b].sum() + RADIUS * (max(len(prior), len(xy)) - len(a))
        if loss < best:
            best = loss
            values = masks[:, a] @ votes[b]
            i = int(values.argmax())
            choice = lane.LANES[i] if values[i] > 0 else None
            result = (choice, len(a), int(values[i]), int(values[0]))
    if result is None:
        raise ValueError("no valid plate forecast")
    return result


def eligible(cars, commands, frames, sides, approach=False):
    # Keep the archived physical geometry. During approach the planner may
    # also propose a return BEFORE the recurrent actor starts driving home.
    ok, group = lane.eligible(cars, commands, frames, sides)
    if approach:
        visible = group & (frames[:,:,2]==sides[:,None]) & (frames[:,:,3]>0)
        x,y,ox,oy = cars[:,:4].T
        depth = (x-1500.)*(1-2*sides)+1500.
        ok |= ((depth>=950)&(depth<=2330)&(np.abs(y-1000.)<360)&(cars[:,6]>.5)
               &(np.maximum(np.abs(ox-x),np.abs(oy-y))>470)&(group.sum(1)>=3)&visible.any(1))
    return ok,group


def _batch(cars, commands, frames, sides, fresh, golden, *, approach=False):
    a, b, z = (np.asarray(k, dtype=np.float32) for k in (cars, commands, frames))
    s = np.asarray(sides)
    n = len(a)
    if (a.shape != (n, 7) or b.shape != (n, 2) or z.shape != (n, 32, 4)
            or s.shape != (n,) or not np.isin(s, (0, 1)).all()
            or not all(np.isfinite(k).all() for k in (a, b, z))):
        raise ValueError("invalid camera batch")
    ready = np.broadcast_to(np.asarray(fresh, dtype=bool), (n,))
    active = ready & ~np.broadcast_to(np.asarray(golden, dtype=bool), (n,))
    ok, group = eligible(a, b, z, s.astype(np.int32), approach)
    targets = np.full(n, np.nan)
    matches = np.zeros(n, dtype=np.int32)
    values = np.zeros((n, 2), dtype=np.float32)
    for i in np.flatnonzero(active & ok):
        choice, num, first, central = query(a[i, 0], s[i], z[i, group[i]])
        matches[i] = num
        if num >= 2 and choice is not None:
            targets[i] = lane.lane_y(choice)
            values[i] = first, central
    return targets, matches, values


def lane_candidates(cars, commands, frames, sides, fresh, golden=False):
    """Shared CPU / GPU observation batch. NaN means neither lane may start."""
    return _batch(cars, commands, frames, sides, fresh, golden)[:2]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    original = _extract()
    if args.export and not TABLE.exists():
        with TABLE.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(original, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    if json.loads(TABLE.read_bytes()) != original:
        raise ValueError("different plate bank")
    print(len(bank()), "templates", original["source_sha256"])
