"""Red-goal snapshot regrade. Frozen inputs and action masks, no actuation or rerender."""
from argparse import ArgumentParser
from hashlib import sha256
import json

from hardware_v3.stop.log import check
from . import plate_choice as p, plate_lookup as lookup, plate_shuffle as sh, plate_transfer as transfer


ROOT = p.net.ROOT
OUT = ROOT / "rules.json"
LANES = tuple(map(str, p.LANES))
PAIRS = {"physics": "old_known", "lookup": "old_lookup", "removed": "old_removed"}
VALUES = dict(king=10, rook=5, horse=3, cannon=3, elephant=2, advisor=2, pawn=1)
LABELS = {team + "_" + kind for team in ("red", "white") for kind in VALUES}


def read(path, digest=None):
    raw = path.read_bytes()
    if digest is not None:
        check(sha256(raw).hexdigest() == digest, "different input " + path.name)
    return json.loads(raw)


def snapshot(labels, entered, *, truth=True):
    """Apply the rule for the LEFT goal only. No negative points for white."""
    check(all(type(i) is int and 0 <= i < len(labels) for i in entered)
          and len(set(entered)) == len(entered), "invalid membership")
    red = white = ignored = unknown = 0
    for i in entered:
        name = labels[i]
        if name not in LABELS:
            check(not truth, "unidentified reference label")
            unknown += 1
            continue
        team, kind = name.split("_")
        if team == "red":
            red += VALUES[kind]
        else:
            white += 1
            ignored += VALUES[kind]
    return dict(score=red, white_count=white, ignored_white_value=ignored, unknown=unknown)


def closed(old, summary):
    """Cross-check the 5 ms event list against every available position snapshot."""
    check(old["end_ms"] == 4050 and set(old["cases"]) == set(p.net.loop.CHECK), "wrong horizon")
    cases = {}
    for layout, arms in old["cases"].items():
        check(set(arms) == set(p.net.loop.f.ARMS), "missing closed-loop arm")
        cases[layout] = {}
        for arm, source in arms.items():
            audit = summary["results"][layout]["arms"][arm]
            raw = read(ROOT / "matches" / f"{layout}_{arm}.json", audit["input_sha256"])
            ref, labels = raw["reference"], source["labels"]
            check(raw["layout"] == layout and raw["fusion"]["arm"] == arm
                  and ref["labels"] == labels and len(labels) == 14 and set(labels) == LABELS,
                  "incorrect closed-loop labels")
            events = []
            for e in source["events"]:
                t, members = e["ms"], e["members"]
                check(type(t) is int and 0 <= t <= 4050 and t % 5 == 0
                      and (not events or t > events[-1]["ms"] and members != events[-1]["members"]),
                      "invalid event ordering")
                out = snapshot(labels, members)
                check(e["red"] == out["score"] and e["white"] == out["ignored_white_value"]
                      and e["net"] == e["red"] - e["white"], "legacy event mismatch")
                events.append(dict(ms=t, members=members, **out))
            check(events and events[0]["ms"] == 0 and not events[0]["members"]
                  and ref["snapshots"][-1]["ms"] == 4050, "incomplete red-goal history")
            for z in ref["snapshots"]:
                present = [j for j, (x, y) in enumerate(z["xy_mm"])
                           if p.sim.inside(x*.001, y*.001)]
                last = next(e for e in reversed(events) if e["ms"] <= z["ms"])
                check(present == last["members"], "membership disagrees with replay")
            first = next((e["ms"] for e in events if e["score"] > 0), None)
            white = next((e["ms"] for e in events if e["white_count"]), None)
            check(first == audit["first_red_ms"] and white == audit["first_white_ms"]
                  and len(events[-1]["members"]) - events[-1]["white_count"] == audit["red_at_end"]
                  and source["events"][-1]["net"] == source["final_net"], "changed goal counts")
            cases[layout][arm] = dict(first_red_ms=first, first_white_ms=white,
                                       final_score=events[-1]["score"], legacy_net=source["final_net"],
                                       events=events, input_sha256=audit["input_sha256"])
    return dict(end_ms=4050, cases=cases)


def masks(source, labels, *, truth):
    check(set(source) == set(LANES), "incomplete lane grid")
    result = {}
    for k in LANES:
        z = source[k]
        row = snapshot(labels, z["entered"], truth=truth)
        check((not truth or not z["start_contacts"]) and z["unknown"] == row["unknown"]
              and z["known"] == row["score"] - row["ignored_white_value"]
              and z["lower"] == z["known"] - 10*z["unknown"], "legacy mask mismatch")
        result[k] = row
    return result


def best(scores):
    """Archive order breaks ties, zero or worse yields the existing empty-goal pass."""
    check(set(scores) == set(LANES), "incomplete scores")
    lane = max(LANES, key=scores.__getitem__)
    return lane if scores[lane] > 0 else "pass"


def red_lookup(bank, hits):
    # Keep every position for alignment. Zero only the weight of other colours
    # by using lookup.query's existing unknown-label convention.
    weighted = [h if h["team"] == "red" else dict(h, kind="unknown") for h in hits]
    z = lookup.query(bank, weighted)
    check(min(z["values"]) >= 0 and z["lane"] == best(dict(zip(LANES, z["values"], strict=True))),
          "wrong lookup objective")
    return z


def select(packet, estimated, bank, family):
    """Only the first image, archived *forecast* membership and template geometry."""
    hits = packet["pieces"]
    check(packet["ms"] == 50 and all(h["view"] == "rear" for h in hits), "unexpected exposure")
    forecast = masks(estimated, [h["team"] + "_" + h["kind"] for h in hits], truth=False)
    red = {k: v["score"] for k, v in forecast.items()}
    old = p.choose(estimated)
    picks = dict(straight="0", pulse4="-4", old_known=old["known"], old_lower=old["lower"],
                 physics=best(red))
    lookups = {}
    removed = [entry for entry in bank if entry[0] != family]
    check(removed and len(removed) == len(bank) - 1, "unknown template family")
    for key, templates in (("lookup", bank), ("removed", removed)):
        prior = lookup.query(templates, hits)
        now = red_lookup(templates, hits)
        check((prior["layout"], prior["matched"]) == (now["layout"], now["matched"]),
              "reweighting changed geometry")
        lookups[key] = dict(old=prior, red=now)
        picks["old_" + key] = prior["lane"]
        picks[key] = now["lane"]
    return dict(lanes=picks, physics_red=red, templates=lookups)


def grade(selection, scored, labels):
    """Truth is used after lane selection. Neither oracle is a runnable policy."""
    check(len(labels) == 14 and set(labels) == LABELS, "wrong 14-piece reference")
    actual = masks(scored, labels, truth=True)
    red = {k: v["score"] for k, v in actual.items()}
    signed = {k: scored[k]["known"] for k in LANES}
    picks = dict(selection["lanes"], oracle=best(red), old_oracle_tiebreak=best(signed))
    red["pass"] = signed["pass"] = 0
    tied = [k for k, z in signed.items() if z == max(signed.values())]
    return dict(lanes=picks, earned={k: red[v] for k, v in picks.items()},
                old_oracle_tied=tied, old_oracle_red_range=[min(red[k] for k in tied),
                                                          max(red[k] for k in tied)],
                actual_red=red, ignored_white_count={k: v["white_count"] for k, v in actual.items()},
                physics_red=selection["physics_red"], templates=selection["templates"])


def verify_old(record, result, earned, removed=None):
    lanes = result["lanes"]
    check((record["choice"]["known"], record["choice"]["lower"]) ==
          (lanes["old_known"], lanes["old_lower"]), "changed old physics lane")
    signed = {k: record["scored"][k]["known"] for k in LANES}
    signed["pass"] = 0
    methods = dict(straight="straight", pulse4="pulse4", known="old_known", lower="old_lower",
                   oracle="old_oracle_tiebreak", lookup="old_lookup")
    check(all(signed[lanes[methods[k]]] == v for k, v in earned.items()), "legacy score mismatch")
    if removed is not None:
        old = result["templates"]["removed"]["old"]
        check(record["lookup"] == result["templates"]["lookup"]["old"]
              and old["lane"] == removed["lane"] and old["layout"] == removed["template"]
              and old["matched"] == removed["matched"]
              and signed[old["lane"]] == removed["earned"], "legacy transfer changed")


def aggregate(cases):
    rows = list(cases.values())
    totals, reselected = {}, {}
    for name in rows[0]["earned"]:
        scored = [r["earned"][name] for r in rows]
        delta = [r["earned"][name] - r["earned"]["straight"] for r in rows]
        totals[name] = dict(total=sum(scored), positive=sum(x > 0 for x in scored),
                            zero=scored.count(0), pass_count=sum(r["lanes"][name] == "pass" for r in rows),
                            better=sum(x > 0 for x in delta), tied=delta.count(0), worse=sum(x < 0 for x in delta),
                            net_vs_straight=sum(delta))
    for new, old in PAIRS.items():
        delta = [r["earned"][new] - r["earned"][old] for r in rows]
        reselected[new] = dict(previous=old, changed=sum(r["lanes"][new] != r["lanes"][old] for r in rows),
                               better=sum(x > 0 for x in delta), tied=delta.count(0), worse=sum(x < 0 for x in delta),
                               change_in_score=sum(delta))
    return dict(count=len(rows), totals=totals, reselected=reselected, cases=cases)


def report():
    check(VALUES == p.net.pf.VALUES and p.TICKS == 36 and p.LANES == (0, -2, 2, -4, 4, -6, 6, -8, 8),
          "changed values or lane ordering")
    files = ("net.json", "matches/summary.json", "choice.json", "shuffle/summary.json", "transfer.json")
    hashes = {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in files}
    old, matches, choice, shuffled, removed = [read(ROOT / path, hashes[path]) for path in files]
    goals = closed(old, matches)
    check(choice["ticks"] == p.TICKS and choice["mu"] == p.MU and shuffled["repeats"] == sh.REPEATS
          and shuffled["seed"] == sh.SEED and transfer.evaluate() == removed, "different source series")
    bank = lookup.library()
    original, variants = {}, {}
    for family, path in p.sources():
        z = choice["cases"][family]
        source = read(path, z["sha256"])
        selected = select(source["packets"][0], z["estimated"], bank, family)
        row = grade(selected, z["scored"], source["reference"]["labels"])
        verify_old(z, row, z["earned"])
        original[family] = dict(**row, family=family, input_sha256=z["sha256"])
    for name, line in shuffled["cases"].items():
        z = read(sh.ROOT / (name + ".json"), line["sha256"])
        family = name.rsplit("_", 1)[0]
        selected = select(z["packet"], z["estimated"], bank, family)
        row = grade(selected, z["scored"], z["labels"])
        verify_old(z, row, line["earned"], removed["cases"][name])
        variants[name] = dict(**row, family=family, input_sha256=line["sha256"])
    check(len(original) == 13 and len(variants) == 52 and set(original) == set(choice["cases"])
          and set(variants) == {f"{name}_{i}" for name in original for i in range(sh.REPEATS)},
          "missing geometry")
    return dict(source="synthetic", sent_frames=0, objective="red pieces in left goal at snapshot",
                white_in_red=0, unknown_prediction=0, lanes=list(LANES), snapshot_ms=5400,
                source_sha256=hashes, closed=goals, original=aggregate(original), shuffle=aggregate(variants))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.save:
        check(not OUT.exists(), "refusing to overwrite rules.json")
    result = report()
    if args.save:
        p.net.loop.cv.write(OUT, result)
    check(read(OUT) == result, "different red-goal regrade")
    for layout, arms in result["closed"]["cases"].items():
        print(layout, [(arm, r["final_score"], r["first_red_ms"]) for arm, r in arms.items()])
    for group in ("original", "shuffle"):
        print(group, {k: v["total"] for k, v in result[group]["totals"].items()},
              result[group]["reselected"])


if __name__ == "__main__":
    main()
