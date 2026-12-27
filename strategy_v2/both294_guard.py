"""Optional conservative fallback. Compare actions under identical continuation."""
import numpy as np

from strategy_v2.both294 import LIMIT


def fallback(heads, proposal, incumbent, late):
    # 105 s action comparison uses the same 111 s continuation (do nothing).
    # No actual 111 s state has been observed while deciding at 105 s.
    step = 1 if late else 3
    r = np.arange(len(proposal))
    a, b = (r, step*proposal), (r, step*incumbent)
    improves = heads["paired_gain"][a] > heads["paired_gain"][b] + LIMIT
    affordable = heads["alert"][a] <= heads["alert"][b]
    return np.where(improves & affordable, proposal, incumbent)
