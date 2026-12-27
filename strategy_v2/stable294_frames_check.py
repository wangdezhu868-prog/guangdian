"""Read-only round-trip checks on a previous CPU-predicted fixture."""
import base64
import gzip
import json

import numpy as np

from strategy_v2.stable294_frames import ROOT, aggregate, goal_masks
from strategy_v2.stable294_frames_preview import old_cases


def verify():
    # Scoring is determined before rounding to millimetres, including bit 31.
    colors = np.ones((1, 32), int)
    colors[0, 31] = 2
    xy = np.zeros((1, 2, 32, 2), np.float32)
    xy[:, :, 0] = [.0335, 1.]
    xy[0, 1, 0] = [.033501, 1.]
    xy[0, 0, 31] = [2.9, .733501]
    xy[0, 1, 31] = [2.9, .7335]
    assert goal_masks(xy, colors).tolist() == [[1 << 31, 1]]
    rows, roles = old_cases()
    summary = aggregate(rows)
    assert len(roles) == 12 and all(s["plus"]-s["minus"] == s["w"]-s["old"] for s in summary)
    removed = next(r for r in rows if r["role"] < 8 and min(r["paths"]) >= 0)
    one = dict(removed, paths=[removed["paths"][0], -1, *removed["paths"][2:]])
    study = aggregate([one]+rows)
    assert [t["n"]-s["n"] for s, t in zip(summary, study)] == [0, 1, 1]
    with np.load(ROOT/"results/reply294/fixed/data.npz") as src:
        data = {k: src[k] for k in ("start", "board", "role", "side", "first_mm", "mid_mm", "mm", "final")}
    lookup = {(r, b, s): i for i, (r, b, s) in enumerate(zip(data["role"], data["board"], data["side"]))}
    changed = routes = 0
    for row in rows:
        i = lookup[row["role"], row["board"], row["side"]]
        head, delta = gzip.decompress(base64.b64decode(row["code"])).split(b"\n", 1)
        game = json.loads(head)
        frames = np.frombuffer(delta, dtype="<i2").reshape(-1, 68).cumsum(0)
        np.testing.assert_array_equal(data["start"][i], frames[0])
        np.testing.assert_array_equal(data["first_mm"][i], frames[1:6])
        for path, details in game["routes"].items():
            leaf, offset = int(path), details["offset"]
            np.testing.assert_array_equal(data["mid_mm"][i, leaf//3], frames[offset:offset+10])
            np.testing.assert_array_equal(data["mm"][i, leaf], frames[offset+10:offset+25])
            np.testing.assert_array_equal(np.rint(data["final"][i, leaf].ravel()*1000), frames[offset+25, 4:])
            changed += int(leaf//3 != game["safe"]//3)
            routes += 1
    assert changed
    print("Historical round trip passed", len(rows), "states", routes, "routes", changed, "different parents")


if __name__ == "__main__":
    verify()
