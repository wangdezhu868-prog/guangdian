"""Paired holdout audit. See strategy_v2.mini_score.combine and mini_lane_score.sample.

Run once with RUN_FOLDER --save. Recount from the compact ledger without
arguments, or supply RUN_FOLDER to verify the raw files and their digests.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import ACTIONS, BASE, BOARDS, BUDGET, HOLDOUT, RERACK, ROLES, SEED, layout, signature


OUTPUT = BASE / "verification.json"
ARMS = ("baseline", "v3")
PHASES = ("regular", "gold")
ORDER = tuple((phase, arm) for phase in PHASES for arm in ARMS)
DRAWS = 16_384
MIN_PAIRS = 480


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def _binding(folder=None, *, previous=None, fixture=False):
    """Verify local CPU-readable inputs and preserve the producer's exact byte digest."""
    path = None if folder is None else Path(folder)/"protocol.json"
    if fixture:
        _check(path is None or not path.exists(), "cannot bypass an existing protocol")
        return dict(protocol=None, protocol_json=None, protocol_sha256=None, actor_metadata=None)
    if path is not None:
        _check(path.is_file(), "missing paired protocol")
        raw = path.read_bytes()
    else:
        text = previous.get("protocol_json")
        _check(isinstance(text,str), "missing archived protocol")
        raw = text.encode("utf8")
    meta, stamp = json.loads(raw), sha256(raw).hexdigest()
    _check(isinstance(meta,dict) and set(meta)=={
        "actor","calibration","split","shard","boards","roles","rerack","budget","sources"
    }, "missing or invalid protocol binding")
    shard = meta["shard"]
    _check(type(shard) is int and 0<shard<=BOARDS and BOARDS%shard==0 and
           meta["boards"]==BOARDS and meta["split"]==HOLDOUT and meta["rerack"]==RERACK,
           "changed board split or shard size")
    _check(meta["roles"]==list(ROLES) and meta["budget"]==BUDGET,
           "changed opponents or wheel budget")
    _check(meta["calibration"] is None or _sha(meta["calibration"]), "invalid calibration digest")
    _check(meta["sources"]==signature(), "changed local sources")
    actor = (BASE/"actor.json").read_bytes()
    _check(meta["actor"]==sha256(actor).hexdigest(), "wrong local actor")
    model = json.loads(actor)
    _check(model.get("schema")==1 and model.get("actions")==list(ACTIONS) and
           model.get("seed")==SEED and model.get("wheel_budget")==BUDGET and
           model.get("pool")==[*ROLES,"raid","raid","recall","self"] and
           model.get("completed")==len(model.get("transitions",[]))==2 and
           len(model.get("family",[]))==2 and _sha(model.get("parent")),
           "actor training metadata mismatch")
    info = {k:model[k] for k in ("schema","actions","seed","pool","completed","transitions","wheel_budget",
                                 "family","parent")}
    # Preserve the exact producer bytes, including CRLF, for ledger-only recounts.
    return dict(protocol=meta, protocol_json=raw.decode("utf8"), protocol_sha256=stamp, actor_metadata=info)


def _manifest(files, domain, binding):
    """Check the complete file grid even on a ledger-only recount."""
    meta = binding["protocol"]
    if meta is None:
        return
    first, shard = HOLDOUT[domain],meta["shard"]
    expected = {f"{domain}_{start}_{phase}.json"
                for start in range(first,first+BOARDS,shard) for phase in PHASES}
    _check(set(files)==expected, f"wrong shard grid in {domain}")
    _check(all(item.get("rows")==shard*len(ROLES)*2*len(ARMS) and _sha(item.get("sha256"))
               and item.get("actor")==meta["actor"] and
               item.get("protocol_sha256")==binding["protocol_sha256"] for item in files.values()),
           f"inconsistent file bindings in {domain}")


def _outcome(record, phase, side):
    """[absolute winner, health flags, own points, rival points]. Valid iff healthy."""
    winner, health, own, rival = record
    _check(all(type(x) is int for x in record) and winner in (-1, 0, 1)
           and health >= 0, "invalid result")
    if not health and phase == "regular":
        expected = -1 if own == rival else (side if own > rival else 1-side)
        _check(min(own, rival) >= 0 and winner == expected, "regular score disagrees with winner")
    # Gold is first entry, not an end-of-round score comparison.
    return record


def read(folder, domain, *, fixture=False):
    return _read(folder,domain,_binding(folder,fixture=fixture))


def _read(folder, domain, binding):
    """Read immutable paired shards. Never align by row number or replace failed games."""
    folder = Path(folder)
    first = HOLDOUT[domain]
    data = {}
    files = {}
    for path in sorted(folder.glob(f"{domain}_*.json")):
        raw = path.read_bytes()
        doc = json.loads(raw)
        phase = doc["phase"]
        _check(doc["domain"] == domain and phase in PHASES, f"bad domain or phase {path.name}")
        meta = binding["protocol"]
        _check(doc.get("actor") == (meta["actor"] if meta else None) and
               doc.get("protocol_sha256") == binding["protocol_sha256"],
               f"wrong actor or protocol in {path.name}")
        start = int(path.stem.split("_")[1])
        _check(path.name == f"{domain}_{start}_{phase}.json", f"bad shard name {path.name}")
        rows = doc["rows"]
        count, remainder = divmod(len(rows), 2 * len(ROLES) * len(ARMS))
        _check(not remainder and count and first <= start and start+count <= first+BOARDS,
               f"incomplete or foreign shard {path.name}")
        files[path.name] = dict(rows=len(rows), sha256=sha256(raw).hexdigest())
        if meta:
            _check(count==meta["shard"] and (start-first)%count==0, f"misaligned shard {path.name}")
            files[path.name].update(actor=doc["actor"],protocol_sha256=doc["protocol_sha256"])
        for row in rows:
            seed, role, side, arm = (row[k] for k in ("seed", "role", "side", "arm"))
            _check(type(seed) is int and start <= seed < start+count and role in ROLES
                   and type(side) is int and side in (0, 1) and arm in ARMS, "invalid trial key")
            _check(type(row["actual_seed"]) is int
                   and row["actual_seed"] == seed + (RERACK if phase == "gold" else 0),
                   "wrong regular board or gold rerack")
            _check(row.get("domain", domain) == domain and row.get("phase", phase) == phase,
                   "inconsistent row phase")
            outcome = _outcome([row[k] for k in ("winner", "health", "own", "rival")], phase, side)
            _check(type(row["valid"]) is int and row["valid"] == int(outcome[1] == 0),
                   "valid disagrees with health")
            cell = data.setdefault((seed, role, side), {})
            _check((phase, arm) not in cell, "duplicate trial key")
            cell[phase, arm] = outcome
    expected = layout(first, BOARDS)
    _manifest(files,domain,binding)
    _check(len(data) == len(expected) and all(len(v) == len(ORDER) for v in data.values()),
           f"incomplete paired trial in {domain}")
    return dict(files=files, ledger=[[*key, *(data[key][p] for p in ORDER)] for key in expected])


def _weights(n, draws, seed):
    # Same board indices across arms, phases, opponents and seats. Integer
    # frequencies avoid allocating draws x boards x cells copies of scores.
    rng = np.random.default_rng(seed)
    ix = rng.integers(n, size=(draws, n), dtype=np.int32)
    ix += np.arange(draws, dtype=np.int32)[:, None] * n
    return np.bincount(ix.ravel(), minlength=draws*n).reshape(draws, n).astype(float)


def _pct(wins, n):
    return round(100 * wins / n, 5) if n else None


def _ci(values):
    if not len(values):
        return None
    return np.quantile(values, [.025, .975]).round(5).tolist()


def _cell(rows, phase, first, weights):
    """Only paired valid cases enter a contrast. Keep a full-sample lower bound too."""
    # Per cluster: starts, paired, baseline wins, v3 wins.
    counts = np.zeros((weights.shape[1], 4))
    wins = [0, 0]
    draws = [0, 0]
    points = [[0, 0], [0, 0]]
    added = lost = 0
    for seed, _, side, br, vr, bg, vg in rows:
        cluster = counts[seed-first]
        cluster[0] += 1
        if phase == "regular":
            pair = (br, vr)
        elif phase == "gold":
            pair = (bg, vg)
        else:
            if br[1] or vr[1] or (phase == "complete" and (bg[1] or vg[1])):
                continue
            pair = (bg if br[0] == -1 else br, vg if vr[0] == -1 else vr)
        if pair[0][1] or pair[1][1]:
            continue
        hit = [int(r[0] == side) for r in pair]
        cluster[1:] += (1, *hit)
        added += int(hit == [0, 1])
        lost += int(hit == [1, 0])
        for i, (winner, _, own, rival) in enumerate(pair):
            wins[i] += hit[i]
            draws[i] += int(winner == -1)
            points[i][0] += own
            points[i][1] += rival
    n = int(counts[:, 1].sum())
    excluded = len(rows)-n
    starts, paired, base, new = (weights @ counts).T
    use = paired > 0
    rates = [100 * x[use] / paired[use] for x in (base, new)]
    delta = 100 * (new[use]-base[use]) / paired[use]
    worst = 100 * (new-base+paired-starts) / starts
    out = dict(starts=len(rows), paired=n, excluded=excluded, boards=int((counts[:, 1] > 0).sum()),
               added=added, lost=lost, delta_pp=_pct(added-lost, n), ci95_pp=_ci(delta),
               bootstrap_nonempty=int(use.sum()),
               worst_excluded_delta_pp=_pct(added-lost-excluded, len(rows)),
               worst_excluded_ci95_pp=_ci(worst))
    for i, arm in enumerate(ARMS):
        cell = out[arm] = dict(wins=wins[i], draws=draws[i], losses=n-wins[i]-draws[i],
                               win_pct=_pct(wins[i], n), ci95_pct=_ci(rates[i]))
        if phase == "regular":
            cell.update(own=points[i][0], rival=points[i][1], margin=points[i][0]-points[i][1])
        if phase in ("match", "complete"):
            cell["weigh_in"] = draws[i]
    if phase in ("match", "complete"):
        # Unknown relative car masses. Do not count a draw as half a win.
        out["weigh_in_delta_bounds_pp"] = [_pct(added-lost-draws[0], n), _pct(added-lost+draws[1], n)]
        out["both_lighter_delta_pp"] = _pct(added-lost+draws[1]-draws[0], n)
    return out


def summarize(ledger, domain, *, draws=DRAWS):
    first = HOLDOUT[domain]
    _check([tuple(row[:3]) for row in ledger] == layout(first, BOARDS), "noncanonical trial keys")
    health = {p+"_"+arm: Counter() for p, arm in ORDER}
    for row in ledger:
        for (phase, arm), record in zip(ORDER, row[3:], strict=True):
            _outcome(record, phase, row[2])
            health[phase+"_"+arm][str(record[1])] += 1
    weights = _weights(BOARDS, draws, SEED + first)
    groups = {"all": ledger}
    for side, name in enumerate(("red", "white")):
        groups[name] = [row for row in ledger if row[2] == side]
        groups["raid_"+name] = [row for row in groups[name] if row[1] == "raid"]
    for role in ROLES:
        groups[role] = [row for row in ledger if row[1] == role]
    tables = {name: {p: _cell(rows, p, first, weights) for p in (*PHASES, "match")}
              for name, rows in groups.items()}
    tables["all"]["complete"] = _cell(ledger, "complete", first, weights)
    main = tables["all"]["match"]
    enough = main["paired"] >= MIN_PAIRS
    return dict(health={k: dict(v) for k, v in health.items()}, groups=tables,
                enough_pairs=enough, meets_match_target=bool(enough and main["ci95_pp"][0] > 0))


def report(folder=None, *, save=False, output=OUTPUT, fixture=False):
    """Recompute the whole artifact. Without shards this cannot attest to raw file integrity."""
    if save and output.exists():
        raise FileExistsError(output)
    _check(not save or folder is not None, "saving requires raw holdout shards")
    _check(not fixture or output.resolve()!=OUTPUT.resolve(), "fixtures cannot certify a holdout")
    previous = None if save else json.loads(output.read_bytes())
    binding = _binding(folder,previous=previous,fixture=fixture)
    domains = {}
    for domain in HOLDOUT:
        raw = (_read(folder, domain, binding) if folder is not None else
               {k: previous["domains"][domain][k] for k in ("files", "ledger")})
        if folder is None:
            _manifest(raw["files"],domain,binding)
        domains[domain] = dict(**raw, **summarize(raw["ledger"], domain))
    result = dict(schema=2, **binding, boards=BOARDS, starts=HOLDOUT, rerack=RERACK, roles=list(ROLES),
                  columns=["seed", "role", "side", *[p+"_"+arm for p, arm in ORDER]],
                  record=["winner", "health", "own", "rival"],
                  bootstrap=dict(draws=DRAWS, seed="SEED + domain start", SEED=SEED,
                                 unit="regular seed including paired rerack", confidence=.95),
                  minimum_pairs=MIN_PAIRS, domains=domains)
    if save:
        with output.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(result, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    else:
        _check(previous == result, "verification differs from recomputed report")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    results = report(args.folder, save=args.save, output=args.output)
    print("raw files verified" if args.folder else "ledger only (raw file hashes not checked)")
    print("domain group phase paired/starts baseline W/D/L v3 W/D/L delta_pp CI95_pp worst_excluded_pp")
    for domain, data in results["domains"].items():
        for group, phases in data["groups"].items():
            for phase, row in phases.items():
                wdl = ["/".join(str(row[a][k]) for k in ("wins", "draws", "losses")) for a in ARMS]
                print(domain, group, phase, f"{row['paired']}/{row['starts']}", *wdl, row["delta_pp"],
                      row["ci95_pp"], row["worst_excluded_delta_pp"])
        print(domain, "meets_match_target", data["meets_match_target"], "health", data["health"])


if __name__ == "__main__":
    main()
