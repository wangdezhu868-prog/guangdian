"""Historical CPU-only fixtures for the offline viewer. Never writes trial outputs."""
import numpy as np

from strategy_v2.stable294_frames import ROOT, RAW, encode, load_json
from strategy_v2.stable294_data import history, labels
from strategy_v2.stable294_policy import Ensemble, decide
from strategy_v2.both294_eval import choices, READ
from strategy_v2.both294 import Both
from strategy_v2.reserve_backward import select, infer, restore, design


def old_cases(limit=36):
    # Balanced, historical sample. No access to the new fixed/noise archives.
    folder = ROOT / "results/reply294/fixed"
    mandatory = set(READ+RAW+("first_cmd", "mid_cmd", "cmd", "risk", "score"))
    subset = np.arange(2304).reshape(12, 96, 2)[:, :limit].flatten()
    with np.load(folder/"data.npz") as f:
        d = {k: f[k][subset] for k in mandatory}
    with np.load(folder/"outcomes.npz") as f:
        game = {k: f[k][subset] for k in f.files}
    plans = choices(d)
    output = {}
    r = np.arange(len(subset))
    full = Ensemble(short=False)
    short = Ensemble(short=True)
    trees = Both()
    first = None
    for late, key in enumerate(("mid", "late")):
        arg, ready = history(d, bool(late))
        truth, valid = labels(d, bool(late))
        active = 3*r+first if late else r
        arg = {k: v[active] for k, v in arg.items()}
        prior = select(infer(design(arg), restore("late" if late else "greedy")), ready[active])
        z = full.batch(arg, bool(late))
        compact = short.batch(arg, bool(late))
        act, tentative = decide(z, prior, ready[active], bool(late))["safe_net"]
        if not late:
            first = act
            output["opening"] = tentative
        else:
            plans["safe_net"] = 3*first+act
        flow = z["movement"].mean(1)
        tr, _ = trees.run(arg, bool(late))
        rec = dict(intent=z["intent"].mean(1), short_intent=compact["intent"].mean(1),
            prior=z["prior"].mean(1), short_prior=compact["prior"].mean(1),
            prob_turn=z["prob_turn"].mean(1), short_turn=compact["prob_turn"].mean(1),
            natural=z["natural"].mean(1), selected=act, ready=ready[active],
            other=z["response"].mean(1).reshape(len(r), 2, 3, 5, 5).sum(-2),
            before=truth["before"][active], where=truth["where"][active],
            pairs=truth["pairs"][active], eligible=valid[active]&ready[active]&(d["role"]<8),
            tree_flows=np.stack([tr[k] for k in ("own_out", "own_in", "rival_out", "rival_in")], -1),
            flows=(truth["flows"][active, :, 0] if late else truth["flows"][active].reshape(len(r), 9, 4))*10,
            net_flows=(flow.mean(2) if late else flow.reshape(len(r), 9, 4))*10)
        output.update({key+"_"+name: v for name, v in rec.items()})
    return encode(d, game, plans, output, False), load_json(folder/"manifest.json")["roles"]
