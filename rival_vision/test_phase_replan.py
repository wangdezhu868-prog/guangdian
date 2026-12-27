from copy import deepcopy
import json
from pathlib import Path

from . import phase_replan as re

st,run = re.st,re.run


def test_distinct_proposals_do_not_enter_earlier_decisions():
    packets = [dict(ms=50*j,side_ready=50*j+33,event=dict(proposal=dict(
        score=.9,box=[180+6*j,80,300,130]))) for j in range(1,6)]
    altered = deepcopy(packets)
    altered[-1]["event"]["proposal"] = None
    a,b = dict(packets=packets),dict(packets=altered)
    assert st.evidence(a,282,1)==st.evidence(b,282,1)
    assert st.evidence(a,283,1)["inner_out"] and not st.evidence(b,283,1)["inner_out"]


def test_recovered_requests_and_causal_prefixes():
    scores = json.loads((run.ROOT/"score.json").read_bytes())
    d = json.loads(st.OUT.read_bytes())
    report = json.loads(re.OUT.read_bytes())
    assert report["source"]==d["parent"]==re.data.digest(run.ROOT/"score.json")
    assert report["script"]==re.data.digest(Path(re.__file__))
    assert report["steering"]==re.data.digest(Path(st.__file__))
    assert d["sent_frames"]==report["sent_frames"]==0
    assert len(d["rows"])==sum(len(v["history"]) for v in scores["table"].values())
    assert len(d["experiments"])==sum(r["admitted"] for r in d["rows"].values())
    for name,r in d["rows"].items():
        key,time = name.split("@")
        ref = scores["table"][key]["history"][time]
        assert all(r[k]==v for k,v in ref.items())
        assert (name in d["experiments"])==r["admitted"]
        if r["admitted"]:
            assert r["travel"]["ms"]==min(150,scores["table"][key]["end_ms"]-int(time))
            if r["arm"]=="continue":
                twin = name.replace("_continue_","_return_")
                a,b = d["experiments"][name],d["experiments"][twin]
                assert r["same_window"]==(r["side_digest"]==d["rows"][twin]["side_digest"])
                assert all(a["arms"][k]["free_motion"]==b["arms"][k]["free_motion"] for k in st.pulse.ARMS)
    assert len(report["rows"])==424
    count = 0
    for name,entry in report["rows"].items():
        assert entry["base"]==scores["table"][name]
        assert bool(entry["wait_out"])==bool(entry["straight"])
        for method in re.METHODS:
            z = entry[method]
            if z:
                count += 1
                stamp = str(z["index"]*150)
                assert entry["base"]["history"][stamp]["admitted"]
                assert z["score"]["actions"][stamp]==method
                assert sum(x==method for x in z["score"]["actions"].values())==1
                assert entry["arm"]!="absent"
    assert count==report["rerendered"]
    for group,arms in report["summary"].items():
        rows = {k:r for k,r in report["rows"].items() if group=="all" or group==r["group"]}
        for arm,methods in arms.items():
            for method,summary in methods.items():
                assert re.paired(rows,arm,method)==summary


def test_first_change_requires_existing_gate_approval():
    archive = json.loads(re.OUT.read_bytes())
    for name,row in archive["rows"].items():
        if not name.startswith("8130000_415_continue_watch_fixed_nominal_"):
            continue
        z = run.runs.unpack(run.ROOT/"matches"/(name+".json.gz"))
        for method in re.METHODS:
            change = re.evaluate(z,method)
            result = row[method]
            if change is None:
                assert result is None
            else:
                i,cmd = change
                assert i==result["index"] and result["command"]==cmd
                assert z["samples"][i]["motion"]["guard"]["action"]=="native"
