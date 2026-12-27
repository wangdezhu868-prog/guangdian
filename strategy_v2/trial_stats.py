"""Read raw CUDA trials, preserving matched seeds, colors and independent periods."""
import argparse
import json
from pathlib import Path

import torch

from strategy_v2.paired_review import layout_bootstrap_diff, save


def load(path):
    path = Path(path)
    spec = json.loads((path / "manifest.json").read_text("utf8"))
    size = spec["layouts"] * len(spec["opponents"]) * 2
    data = {}
    for arm in spec["models"]:
        raw = json.loads((path / (arm + ".json")).read_text("utf8"))
        if any(len(v) != size for v in raw.values()):
            raise ValueError(f"Truncated trial {arm}")
        data[arm] = {k: torch.tensor(v, device="cuda") for k, v in raw.items()}
    return spec, data


def count(pts):
    valid = int(pts.isfinite().sum())
    if not valid:
        raise ValueError("All observations invalid")
    return dict(valid=valid, wins=int((pts == 1).sum()), losses=int((pts == 0).sum()),
                ties=int((pts == .5).sum()), pct=round(float(pts.double().nanmean()) * 100, 2))


def points(d, side, score=None):
    if score is None:
        w = d["winner"]
        p = (1. + (w == side).float() - (w == (1 - side)).float()) * .5
    else:
        i = torch.arange(len(side), device=side.device)
        p = .5 + .5 * torch.sign(score[i, side] - score[i, 1 - side])
    return p.masked_fill(~d["valid"].bool(), torch.nan)


def summarize(folder, gold_folder=None, gold_model="ppo"):
    spec, data = load(folder)
    opp, n = spec["opponents"], spec["layouts"]
    sides = torch.arange(2 * len(opp) * n, device="cuda") % 2
    index = torch.arange(len(sides), device="cuda")
    gold = None
    if gold_folder:
        gs, gd = load(gold_folder)
        if spec["golden"] or not gs["golden"] or any(
            spec[k] != gs[k] for k in ("layouts", "opponents", "dr", "first_seed", "gold_offset")
        ):
            raise ValueError("Different seeds, opponent order, domain, or period")
        gold = points(gd[gold_model], sides)

    def grid(x):
        return x.reshape(len(opp), n, 2).transpose(0, 1).flatten(1)

    out, grids = {}, {}
    for name, d in data.items():
        p = points(d, sides)
        valid = p.isfinite()
        own = d["score"][index, sides]
        risk = d["foul_counts"][index, sides]
        rec = out[name] = count(p)
        rec.update(contact_games=int(((risk.sum(-1) > 0) & valid).sum()),
                   contact_counts=risk[valid].sum(0).tolist(),
                   own_score_sum=int(own[valid].sum()), own_scored=int(((own > 0) & valid).sum()))
        grids[name] = {"period": grid(p)}
        if not spec["golden"]:
            assert torch.allclose(p, points(d, sides, d["score"]), equal_nan=True)
            held = (d["state"][index, sides, 1] > 0) & valid
            rec.update(held=int(held.sum()), held_scored=int(((own > 0) & held).sum()),
                       peak_then_zero=int(((d["peak"][index, sides] > 0) & (own == 0) & valid).sum()))
            if held.any():
                rec["hold_start_median_s"] = round(float(d["state"][index, sides, 1][held].quantile(.5)), 2)
            for tag in ("margin5", "margin10"):
                pp = points(d, sides, d[tag])
                rec[tag] = count(pp)
                grids[name][tag] = grid(pp)
        else:
            wins = p == 1
            rec["win_median_s"] = round(float(d["gold_time"][wins].median()), 3) if wins.any() else None
        if gold is not None:
            used = valid & (p == .5)
            final = torch.where(used, gold, p)
            rec["match"] = count(final)
            rec["match"]["gold_wins"] = int((used & (gold == 1)).sum())
            rec["match"]["gold_contact_games"] = int((used & gold.isfinite() &
                (gd[gold_model]["foul_counts"][index, sides].sum(-1) > 0)).sum())
            grids[name]["match"] = grid(final)
            for tag in ("margin5", "margin10"):
                alt = points(d, sides, d[tag])
                alt_final = torch.where(alt == .5, gold, alt)
                rec["match_" + tag] = count(alt_final)
                grids[name]["match_" + tag] = grid(alt_final)
        rec["by_opponent"] = {
            o: {k: count(v[:, 2*i:2*i+2]) for k, v in grids[name].items()} for i, o in enumerate(opp)}
    baseline = next(iter(data))
    deltas = {arm: {tag: layout_bootstrap_diff(g, grids[baseline][tag]) for tag, g in parts.items()}
              for arm, parts in grids.items() if arm != baseline}
    return dict(baseline=baseline, gold_folder=str(gold_folder) if gold_folder else None,
                gold_model=gold_model if gold is not None else None, arms=out, paired_vs_baseline=deltas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gold-folder", type=Path)
    parser.add_argument("--gold-model", default="ppo")
    args = parser.parse_args()
    result = summarize(args.folder, args.gold_folder, args.gold_model)
    save(args.folder / ("summary.json" if not args.gold_folder else f"match_{args.gold_model}.json"), result)
    for name, row in result["arms"].items():
        print(name, "W/L/T", row["wins"], row["losses"], row["ties"],
              "points", row["pct"], "contact games", row["contact_games"], "scored", row["own_scored"],
              "held", row.get("held"), "5 mm", row.get("margin5", {}).get("pct"),
              "match", row.get("match", {}).get("pct"))
    print(result["paired_vs_baseline"])
