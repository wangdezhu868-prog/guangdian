from collections import Counter
from pathlib import Path
import pytest

from vision_net.infer import LIMITS, YoloDetector, apply_match_rules, load_detector, read_image, read_json

ROOT=Path(__file__).resolve().parent.parent


def test_explicit_backend_requires_matching_weights():
    with pytest.raises(ValueError,match="requires .pt"):
        load_detector("model.onnx",device="cuda")
    with pytest.raises(ValueError,match="requires .onnx"):
        load_detector("model.pt",device="cpu")


def test_stock_and_planar_separation_preserve_raw_identity():
    def obs(identity,x,score):
        return dict(id=identity,x=x,y=300.,team="red",kind="king",raw_kind="king",
                    value=10,detector_score=score,reject_reason=None)
    packet=apply_match_rules({"pieces":[obs(1,567,.7),obs(2,500,.9),obs(3,525,.5)]})
    assert [(p["id"],p["kind"]) for p in packet["pieces"]]==[(2,"king"),(1,"unknown")]
    assert packet["pieces"][1]["reject_reason"]=="inventory_limit"
    assert packet["pieces"][1]["raw_kind"]=="king"
    assert packet["suppressed_overlaps"][0]["suppressed_by"]==2


def test_exported_detector_on_calibrated_example():
    base=ROOT/"vision"/"example"
    packet=YoloDetector().detect(read_image(base/"camera.png"),read_json(base/"calibration.json"))
    assert packet["units"]=="mm" and packet["frame"]=="field"
    assert len(packet["pieces"])==32 and len(packet["suppressed_overlaps"])==1
    counts=Counter((p["team"],p["kind"]) for p in packet["pieces"])
    assert all(n<=LIMITS[kind] for (_,kind),n in counts.items() if kind in LIMITS)
