"""Synthetic ledgers exercise accounting only. They are never saved under policy/."""
import json
from hashlib import sha256

import numpy as np
import pytest

from src.match_runtime.policy import report as audit


def outcome(side, won, health=0):
    if won is None or health:
        return [-1, health, 1, 1]
    return [side if won else 1-side, 0, 3 if won else 1, 1 if won else 3]


def fixtures(folder, domain):
    start = audit.HOLDOUT[domain]
    for seed in range(start, start+audit.BOARDS):
        for phase in audit.PHASES:
            rows = []
            for _, role, side in audit.layout(seed, 1):
                for arm in audit.ARMS:
                    # All eight starts in a layout share the same outcome.
                    win = (arm == "v3") == (seed == start)
                    winner, health, own, rival = outcome(side, win)
                    rows.append(dict(seed=seed, actual_seed=seed+(audit.RERACK if phase == "gold" else 0),
                                     role=role, side=side, arm=arm, winner=winner,
                                     health=health, valid=1, own=own, rival=rival))
            path = folder / f"{domain}_{seed}_{phase}.json"
            if phase == "gold":
                rows.reverse()  # prove a keyed join, never positional pairing
            path.write_text(json.dumps(dict(domain=domain, phase=phase, rows=rows)), encoding="utf8")


def test_bootstrap_resamples_whole_boards_preserving_opponents_and_seats(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "BOARDS", 2)
    fixtures(tmp_path, "random")
    raw = audit.read(tmp_path, "random", fixture=True)
    assert len(raw["files"]) == 4
    a = audit.summarize(raw["ledger"], "random", draws=512)
    assert not a["enough_pairs"] and not a["meets_match_target"]
    g = a["groups"]
    for name in ("all", "raid", "red", "white", "raid_white", "raid_red"):
        for stage in ("regular", "gold", "match"):
            cell = g[name][stage]
            assert cell["paired"] == cell["starts"] == cell["added"] + cell["lost"]
            assert cell["delta_pp"] == 0
            assert cell["ci95_pp"] == [-100., 100.]
            assert cell["baseline"]["ci95_pct"] == [0., 100.]
    assert g["raid_white"]["match"]["starts"] == 2
    assert g["red"]["match"]["starts"] == 8
    assert g["all"]["regular"]["v3"]["margin"] == 0


def test_independent_rerack_conditional_use_unresolved_mass_and_paired_failures():
    win, lose, draw, bad = [outcome(0, z) for z in (True, False, None)] + [outcome(0, None, 16)]
    rows = [
        [0, "ppo", 0, win, draw, bad, win],   # unused gold failure on direct win
        [0, "br2", 0, draw, win, draw, lose], # only baseline needs weighing
        [0, "br3", 0, lose, draw, win, bad],  # required gold failed, exclude entire pair
        [0, "raid", 0, draw, draw, lose, draw],
        [1, "ppo", 0, bad, win, win, win],    # regular failed, independent gold usable
    ]
    # Enumerate the board draws exactly, including an empty draw after exclusion.
    weights = np.array([[2, 0], [1, 1], [1, 1], [0, 2]], dtype=float)
    def stage(phase):
        return audit._cell(rows, phase, 0, weights)
    assert stage("regular")["paired"] == 4
    assert stage("gold")["paired"] == 3
    assert stage("complete")["paired"] == 2
    m = stage("match")
    assert m["paired"] == 3 and m["excluded"] == 2
    assert m["bootstrap_nonempty"] == 3
    assert m["baseline"]["wins"] == 1 and m["v3"]["wins"] == 2
    assert m["added"] == 1 and m["lost"] == 0
    assert m["baseline"]["weigh_in"] == m["v3"]["weigh_in"] == 1
    assert m["weigh_in_delta_bounds_pp"] == [0., 66.66667]
    assert m["delta_pp"] == 33.33333 and m["worst_excluded_delta_pp"] == -20.


def test_no_valid_pair_must_not_look_like_a_draw():
    bad = outcome(0, None, 16)
    cell = audit._cell([[0, "raid", 0, bad, bad, bad, bad]], "match", 0, np.ones((3, 1)))
    assert cell["paired"] == 0 and cell["excluded"] == 1
    assert cell["delta_pp"] is None and cell["ci95_pp"] is None
    assert cell["worst_excluded_delta_pp"] == -100.


@pytest.mark.parametrize("fault", ["duplicate", "missing", "offset", "winner", "valid", "role", "seed"])
def test_reject_shuffled_pair_identities_and_contradictory_validity(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(audit, "BOARDS", 2)
    fixtures(tmp_path, "brake80")
    key = audit.HOLDOUT["brake80"]
    phase = "gold" if fault == "offset" else "regular"
    path = tmp_path / f"brake80_{key}_{phase}.json"
    doc = json.loads(path.read_bytes())
    rows = doc["rows"]
    if fault == "duplicate":
        rows[0] = rows[1]
    elif fault == "missing":
        rows.pop()
    elif fault == "offset":
        rows[0]["actual_seed"] = key
    elif fault == "winner":
        rows[0]["winner"] = -1
    elif fault == "valid":
        rows[0]["health"] = 16
    elif fault == "role":
        rows[0]["role"] = "foreign"
    elif fault == "seed":
        rows[0].update(seed=key+1, actual_seed=key+1)
    path.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError):
        audit.read(tmp_path, "brake80", fixture=True)


def test_save_is_exclusive_ledger_can_recount_and_raw_hashes_must_match(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "BOARDS", 2)
    for domain in audit.HOLDOUT:
        fixtures(tmp_path, domain)
    output = tmp_path / "summary.json"
    with pytest.raises(ValueError, match="missing paired protocol"):
        audit.report(tmp_path, save=True, output=output)
    result = audit.report(tmp_path, save=True, output=output, fixture=True)
    with pytest.raises(FileExistsError):
        audit.report(tmp_path, save=True, output=output)
    assert audit.report(output=output, fixture=True) == audit.report(tmp_path, output=output, fixture=True) == result
    path = next(tmp_path.glob("*_regular.json"))
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="recomputed"):
        audit.report(tmp_path, output=output, fixture=True)
    result["domains"]["random"]["groups"]["all"]["match"]["paired"] = 12345
    output.write_text(json.dumps(result), encoding="utf8")
    with pytest.raises(ValueError, match="recomputed"):
        audit.report(output=output, fixture=True)


def bound_fixtures(folder,monkeypatch):
    """A two-board version of train.verify. No training or device imports."""
    monkeypatch.setattr(audit,"BOARDS",2)
    monkeypatch.setattr(audit,"BASE",folder)
    actor = dict(schema=1,actions=list(audit.ACTIONS),seed=audit.SEED,wheel_budget=audit.BUDGET,
                 pool=[*audit.ROLES,"raid","raid","recall","self"],completed=2,transitions=[[1,1,1]]*2,
                 family=[0.,0.],parent="1"*64,
                 weights=[[0.]*4]*16,gold=[0.,0.])
    model = folder/"actor.json"
    model.write_text(json.dumps(actor),encoding="utf8")
    meta = dict(actor=sha256(model.read_bytes()).hexdigest(),calibration=None,split=audit.HOLDOUT,shard=1,
                boards=2,roles=list(audit.ROLES),rerack=audit.RERACK,budget=audit.BUDGET,
                sources=audit.signature())
    protocol = folder/"protocol.json"
    protocol.write_bytes(json.dumps(meta).encode()+b"\r\n")
    for domain in audit.HOLDOUT:
        fixtures(folder,domain)
    bind_shards(folder,meta)
    return meta


def bind_shards(folder,meta):
    raw = json.dumps(meta).encode()+b"\r\n"
    (folder/"protocol.json").write_bytes(raw)
    for path in folder.glob("*_*_*.json"):
        doc = json.loads(path.read_bytes())
        doc.update(actor=meta["actor"],protocol_sha256=sha256(raw).hexdigest())
        path.write_text(json.dumps(doc),encoding="utf8")


def test_bound_report_recomputes_source_and_protocol(tmp_path,monkeypatch):
    meta = bound_fixtures(tmp_path,monkeypatch)
    path = tmp_path/"summary.json"
    result = audit.report(tmp_path,save=True,output=path)
    assert result["protocol"]==meta
    assert result["protocol_sha256"]==sha256((tmp_path/"protocol.json").read_bytes()).hexdigest()
    assert result["actor_metadata"]["pool"]==[*audit.ROLES,"raid","raid","recall","self"]
    assert result==audit.report(output=path)==audit.report(tmp_path,output=path)
    with pytest.raises(ValueError,match="bypass"):
        audit.read(tmp_path,"random",fixture=True)
    result["protocol_json"] = result["protocol_json"].strip()
    path.write_text(json.dumps(result),encoding="utf8")
    with pytest.raises(ValueError,match="file bindings"):
        audit.report(output=path)


@pytest.mark.parametrize("fault",["actor","protocol","unsigned","local","sources","budget","split",
                                  "roles","boards","rerack","shard","calibration","pool"])
def test_protocol_drift_or_mixed_shards_are_rejected(tmp_path,monkeypatch,fault):
    meta = bound_fixtures(tmp_path,monkeypatch)
    path = next(tmp_path.glob("random_*_gold.json"))
    if fault in ("actor","protocol","unsigned"):
        doc = json.loads(path.read_bytes())
        if fault=="unsigned":
            doc.pop("protocol_sha256")
        else:
            doc["actor" if fault=="actor" else "protocol_sha256"] = "f"*64
        path.write_text(json.dumps(doc),encoding="utf8")
    elif fault=="local":
        model = tmp_path/"actor.json"
        model.write_bytes(model.read_bytes()+b" ")
    else:
        if fault=="pool":
            model = tmp_path/"actor.json"
            actor = json.loads(model.read_bytes())
            actor["pool"] = list(audit.ROLES)
            model.write_text(json.dumps(actor),encoding="utf8")
            meta["actor"] = sha256(model.read_bytes()).hexdigest()
        else:
            # Rebind every file to the altered protocol. Digest agreement alone
            # must not validate a foreign model, experiment design or code base.
            changes = dict(sources={},budget=.65,split={"random":0},roles=list(reversed(audit.ROLES)),
                           boards=3,rerack=1,shard=2,calibration="bad")
            meta[fault] = changes[fault]
        bind_shards(tmp_path,meta)
    with pytest.raises(ValueError):
        audit.read(tmp_path,"random")
