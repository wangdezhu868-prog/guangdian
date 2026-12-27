"""End-to-end test with actual detector and policy weights on generated frames."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import pytest
from . import push_playback as replay

ARCHIVE=Path(__file__).resolve().parent/"results"/"consumption"


@pytest.mark.parametrize("team",["red","white"])
def test_inference_proposal_is_not_commitment(team):
    cv2.setNumThreads(1)
    with replay.loop.models() as models,TemporaryDirectory() as temp:
        folder=Path(temp)
        motion,*rig=replay.loop.synthetic(folder)
        folder,motion,_=replay.board_scene(folder,motion,rig)
        a,b=[replay.command(models,team,folder,motion,rig,use) for use in (False,True)]
    expected=next(r for r in json.loads((ARCHIVE/"push.json").read_text(encoding="utf8")) if r["team"]==team)
    assert a["session_sha256"]==json.loads((ARCHIVE/f"plan_{team}.json").read_text(encoding="utf8"))["session_sha256"]
    assert replay.pair(a,b)==expected
    assert expected["inserted"]==(14 if team=="white" else 0)
    assert expected["changes"]==dict(forward=7 if team=="white" else 0,proposal=12 if team=="white" else 0,
                                     active=0,request=0,feasible=14 if team=="white" else 0)
    for row in expected["rows"]:
        if row["baseline"]["proposal"]!=row["push"]["proposal"]:
            assert row["baseline"]["proposal"]==9 and row["push"]["proposal"]==10
    for run in (a,b):
        for row in run["rows"]:
            ex=row.get("policy_execution")
            if ex:
                assert ex["execute"]["active_skill"]==0 and not ex["execute"]["switch"]
    assert a["heartbeat"]==b["heartbeat"] and a["heartbeat_ready"]==b["heartbeat_ready"]


def test_pair_rejects_changed_input():
    base=json.loads((ARCHIVE/"plan_red.json").read_text(encoding="utf8"))
    trial=json.loads(json.dumps(base))
    event=next(r for r in trial["rows"] if r.get("policy_execution"))
    event["policy_execution"]["plan"]["opp_kin"][0]+=1.
    with pytest.raises(ValueError,match="input changed"):
        replay.pair(base,trial)
