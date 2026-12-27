"""Rebuild the paired summaries and CSV from existing raw GPU episodes, without re-simulation."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from strategy_v2.trial_stats import summarize, save

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "strategy_v2/results/strategy_next"
PAIRS = {
    "bank": "bank_gold", "held": "gold_held", "held_dr": "gold_held_dr",
    "stress": "stress_gold", "late": "late_gold", "latecheck": "latecheck_gold",
    "latecheck_dr": "latecheck_gold_dr",
}


def verify(folder):
    meta = json.loads((folder / "manifest.json").read_text("utf8"))
    for name, digest in meta["sha256"].items():
        if sha256((ROOT / name).read_bytes()).hexdigest() == digest:
            continue
        for zip_path in folder.parent.glob("*_sources.zip"):
            with ZipFile(zip_path) as src:
                if name in src.namelist() and sha256(src.read(name)).hexdigest() == digest:
                    break
        else:
            raise ValueError(f"Unmatched source or weights: {folder.name} {name}")
    return meta


def main(root):
    rows = []
    folders = ("screen", "openings", "gold_screen", "gold_validation", *PAIRS, *PAIRS.values())
    meta = {name: verify(root / name) for name in folders}
    for name in folders:
        path = root / name
        spec = meta[name]
        other = PAIRS.get(name)
        gold = root / other if other else None
        results = summarize(path)
        save(path / "summary.json", results)
        if other:
            for model in meta[other]["models"]:
                save(path / f"match_{model}.json", summarize(path, gold, model))
            results = summarize(path, gold, "ppo")
        for arm, r in results["arms"].items():
            match = r.get("match", {})
            delta = results["paired_vs_baseline"].get(arm, {}).get("match" if other else "period", {})
            rows.append(dict(
                experiment=name, period="gold" if spec["golden"] else "regulation",
                arm=arm, first_layout=spec["first_seed"] + (spec["gold_offset"] if spec["golden"] else 0),
                layouts=spec["layouts"], domain_randomization=spec["dr"],
                opponents="|".join(spec["opponents"]), scheduled=2*spec["layouts"]*len(spec["opponents"]),
                valid=r["valid"], wins=r["wins"], losses=r["losses"], ties=r["ties"],
                contact_games=r["contact_games"], waits=r.get("held"), waits_scoring=r.get("held_scored"),
                match_gold="ppo" if other else None, final_wins=match.get("wins"),
                final_losses=match.get("losses"), pending=match.get("ties"), final_pct=match.get("pct"),
                compare_to=results["baseline"], paired_n=delta.get("common_games"),
                delta_pp=delta.get("diff_pp"), ci95_pp=delta.get("ci95"),
            ))
    with (root / "trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for period in ("regulation", "gold"):
        subset = [r for r in rows if r["period"] == period]
        print(period, sum(r["scheduled"] for r in subset), "valid", sum(r["valid"] for r in subset))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    main(**vars(parser.parse_args()))
