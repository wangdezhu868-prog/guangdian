"""Synthetic luma, no device imports. Exercise archive, replay and load bindings."""
from copy import deepcopy
import json

import cv2
import numpy as np
import pytest

from .capture import luma_copy
from .log import CLOCK
from .overhead import dictionary, lens_hash
from . import witness as w


def example(root):
    profile = dict(id="SIM",size=[192,128],crop=None,lens_position=None,optics="SIM")
    K = [[200.,0.,96.],[0.,200.,64.],[0.,0.,1.]]
    lens = dict(camera="front",profile=profile,K=K,D=[0.]*5,rectified_K=K,
                model="pinhole",reject=[],source="synthetic")
    settings = dict(run_id="SYN-1",source="synthetic",mode="fixed_push",
                    sync=dict(mode="shared_host"))
    meta = dict(schema=1,profile=profile,boot="SYNTHETIC-BODY",source="synthetic",clock=CLOCK,
                run_id="SYN-1",camera="front",lens=lens_hash(lens),events=[])
    raw = root/"raw.y8"
    with raw.open("xb") as f:
        for i in range(4):
            gray = np.full((128,192),255,np.uint8)
            gray[24:96,50:122] = cv2.aruco.generateImageMarker(dictionary(),4,72)
            gray[:8,:8] = i*30
            f.write(gray.tobytes())
            t = 1000000000+i*20000000
            meta["events"].append(dict(sensor_ns=t,seq=25+i,exposure_us=1000.,
                                       received_ns=t+2000000,saved_ns=t+3000000))
    w.finalize(root,meta,[0,0,8,8],50)
    return lens,settings,raw


def test_frame_is_detached():
    for stride in (80,90):
        src = np.zeros((60,stride),np.uint8)
        gray = luma_copy(src,80,40)
        src[:] = 9
        assert gray.shape==(40,80) and not gray.any() and gray.flags.c_contiguous


def test_replay_and_labels(tmp_path):
    lens,settings,raw = example(tmp_path)
    top = w.decode(tmp_path,lens,preview=tmp_path/"png",interval=(1,2))
    assert [r["level"] for r in top["events"]] == [0.,30.,60.,90.]
    assert all("4" in r["corners"] for r in top["events"])
    assert sorted(p.name for p in (tmp_path/"png").iterdir()) == ["000001.png","000002.png"]
    trace = w.annotation(top,settings,5)
    assert all(r["count"] is None for r in trace["events"])
    path = tmp_path/"marks.csv"
    w.label_template(path,trace)
    header,blank = path.read_text(encoding="utf-8-sig").splitlines()
    identity = blank.removesuffix(",,," )
    assert identity == "SYN-1,"+top["meta_sha256"]+",5"
    def spans(*entries):
        path.write_text(header+"\n"+"".join(identity+","+line+"\n" for line in entries))
    spans("0,1,5","3,3,0")
    trace = w.annotation(top,settings,5,path)
    assert [r["count"] for r in trace["events"]] == [5,5,None,0]
    assert w.verify(raw,top,lens,settings,5,trace) == top["raw_sha256"]
    spans("0,1,5","1,3,0")
    with pytest.raises(ValueError,match="overlapping"):
        w.annotation(top,settings,5,path)
    spans("0,4,5")
    with pytest.raises(ValueError,match="invalid frame"):
        w.annotation(top,settings,5,path)
    stale = deepcopy(top)
    stale["events"][1]["corners"] = {}
    with pytest.raises(ValueError,match="top log"):
        w.verify(raw,stale,lens,settings,5,trace)
    trace["events"][1]["sensor_ns"] += 1
    with pytest.raises(ValueError,match="exposure"):
        w.verify(raw,top,lens,settings,5,trace)


def test_labels_bound_to_trial(tmp_path):
    lens,settings,raw = example(tmp_path)
    top = w.decode(tmp_path,lens)
    path = tmp_path/"marks.csv"
    path.write_text("first_frame,last_frame,count\n0,1,1\n")
    with pytest.raises(ValueError,match="label-template"):
        w.annotation(top,settings,5,path)
    header = ",".join(w.LABELS)+"\n"
    identity = ["SYN-1",top["meta_sha256"],"5"]
    path.write_text(header + ",".join(identity)+",0,1,1\n")
    trace = w.annotation(top,settings,5,path)
    for i,wrong in enumerate(["wrong-run","a"*64,"15"]):
        fields = identity.copy()
        fields[i] = wrong
        path.write_text(header + ",".join(fields)+",0,1,1\n")
        with pytest.raises(ValueError,match="label identity"):
            w.annotation(top,settings,5,path)
        mixed = deepcopy(trace)
        mixed["label_rows"][0][w.IDENTITY[i]] = wrong
        with pytest.raises(ValueError,match="label identity"):
            w.verify(raw,top,lens,settings,5,mixed)
    trace["events"][0]["count"] = 0
    with pytest.raises(ValueError,match="frame counts"):
        w.verify(raw,top,lens,settings,5,trace)


def test_broken_streams(tmp_path):
    lens,settings,raw = example(tmp_path)
    with pytest.raises(ValueError,match="lens mismatch"):
        w.decode(tmp_path,dict(lens,reject=["bad"]))
    original = raw.read_bytes()
    raw.write_bytes(original[:-1])
    with pytest.raises(ValueError,match="length"):
        w.decode(tmp_path,lens)
    raw.write_bytes(b"\xff"+original[1:])
    with pytest.raises(ValueError,match="digest"):
        w.decode(tmp_path,lens)
    raw.write_bytes(original)
    metadata = tmp_path/"metadata.json"
    data = w.read(metadata)
    data["events"][0]["corners"] = {}
    metadata.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="original exposure"):
        w.decode(tmp_path,lens)
