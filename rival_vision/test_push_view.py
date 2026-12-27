"""Offline page reproducibility, exact image provenance and keyboard/step playback."""
from base64 import b64decode
from hashlib import sha256
import json
import math
import shutil
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import push_view as view


def source():
    return (view.ROOT/"push_view.html").read_text(encoding="utf8")


def embedded():
    return json.loads(source().split("const data=", 1)[1].split(";\n", 1)[0])


def test_exact_camera_pixels_and_decision_clock():
    html = source()
    assert html == view.page()
    assert all(s not in html for s in ("/*payload*/", "https://", "http://", "fetch(", "<script src="))
    payload = embedded()
    raw = (view.ROOT/"contact_red.json").read_bytes()
    assert payload["sha"] == sha256(raw).hexdigest()
    data = json.loads(raw)
    assert payload["first"] == 725 and payload["group"] == [0,1,2,3,4]
    assert len(payload["frames"]) == 17
    for i, frame in enumerate(payload["frames"]):
        at, now = data["reference"]["snapshots"][2*i:2*i+2]
        assert frame["t"] == frame["exposure"]+100 == now["ms"] == 150*(i+1)
        assert frame["prior"] == at["xy_mm"] and frame["truth"] == now["xy_mm"]
        assert frame["own"] == now["own_mm"] and frame["rival"] == now["rival_mm"]
        hashes = data["record"]["moving_samples"][i]["exposure"]["image_sha256"]
        for k in ("front", "rear"):
            fmt, png = frame["images"][k].split(",", 1)
            assert fmt == "data:image/png;base64"
            image = cv2.imdecode(np.frombuffer(b64decode(png, validate=True), np.uint8), cv2.IMREAD_COLOR)
            assert sha256(image.tobytes()).hexdigest() == hashes[k]


def test_counts_reproduce_published_scores_at_all_phases():
    payload = embedded()
    group = set(payload["group"])
    slices = dict(before=slice(4), straddling=slice(4,5), after=slice(5,None))
    assert set(payload["names"]) == set(view.METHODS) and len(view.METHODS) == 10
    for k in view.METHODS:
        for phase, section in slices.items():
            scores = payload["scores"][k][phase]
            errors, cohort, extra = [], 0, 0
            for frame in payload["frames"][section]:
                pane = frame["methods"][k]
                ids = set()
                for x,y,j in pane["points"]:
                    if j is None:
                        extra += 1
                        continue
                    assert j not in ids
                    err = math.dist((x,y), frame["truth"][j])
                    assert err <= 25.
                    ids.add(j)
                    errors.append(err)
                assert len(ids) == pane["hits"] == len(pane["points"])-pane["extra"]
                assert pane["first"] == len(ids.intersection(group))
                cohort += pane["first"]
            assert cohort == scores["first"]["hits"] and extra == scores["all"]["extra"]
            assert view.cv.stats(errors) == scores["all"]["matched_mm"]
    assert payload["scores"]["stock"]["after"]["all"]["hits"] == 65
    assert payload["scores"]["full"]["after"]["all"]["hits"] == 168
    assert payload["scores"]["over"]["after"]["all"]["hits"] == 102


def test_wrong_origin_and_changed_pixels_are_rejected():
    shot = np.zeros((3, 4, 3), np.uint8)
    scene = SimpleNamespace(draw=lambda *args:dict(front=shot, rear=shot))
    state = dict(ms=50, own_mm=[0., 0.])
    recorded = dict(odom_mm=[10., 0.], image_sha256=dict(front="0"*64))
    with pytest.raises(ValueError, match="pose"):
        view.camera_images(scene, state, recorded)
    recorded["odom_mm"] = state["own_mm"]
    with pytest.raises(ValueError, match="pixels"):
        view.camera_images(scene, state, recorded)


@pytest.mark.skipif(shutil.which("node") is None, reason="requires node for JS smoke test")
def test_native_player_steps_two_panels_and_camera_switch(tmp_path):
    code = source().split("<script>", 1)[1].split("</script>", 1)[0]
    script = tmp_path/"push.js"
    script.write_text("""
const assert=require("node:assert/strict"),elements={};
const document={getElementById:id=>elements[id]??={value:"",click(){if(!this.disabled)this.onclick()}}};
let interval;
function setInterval(fn,ms){assert.equal(ms,600);interval=fn;return 1}
function clearInterval(){interval=null}
"""+code+"""
assert.equal(left.value,"stock");assert.equal(right.value,"full");
assert.equal(+slider.max,16);assert.equal(+slider.value,5);
assert.match($("table").innerHTML,/168\\/168/);
assert.match($("table").innerHTML,/102\\/168/);
for(const mode of ["local","field"]){
 zoom.value=mode;zoom.onchange();
 for(const k of keys){
  $("table").onclick({target:{dataset:{key:k}}});assert.equal(right.value,k);
  for(let i=0;i<17;i++){
   seek(i);assert.equal($("when").textContent,(i+1)*150+" ms");
   assert.equal($("exposure").textContent,i*150+50+" ms");
   assert.equal($("front").src,frames[i].images.front);assert.equal($("rear").src,frames[i].images.rear);
   for(const panel of ["panelA","panelB"]){
    const s=$(panel).innerHTML;
    assert.match(s,/<svg/);assert.match(s,/红方本车/);assert(!/undefined|NaN|Infinity/.test(s));
   }
  }
 }
}
for(const s of ["before","straddling","now","after"]){
 scope.value=s;scope.onchange();assert.equal(($("table").innerHTML.match(/<tr /g)||[]).length,10);
}
$("jump").onclick({target:{dataset:{i:"4"}}});assert.equal(+slider.value,4);
assert.match($("phase").textContent,/跨首次接触/);
$("back").click();assert.equal(+slider.value,3);
$("next").click();assert.equal(+slider.value,4);
document.onkeydown({key:"ArrowLeft",target:{matches:()=>false}});assert.equal(+slider.value,3);
$("play").click();assert(timer);interval();assert.equal(+slider.value,4);
$("play").click();assert.equal(timer,null);
seek(16);$("play").click();assert.equal(+slider.value,0);
for(let j=0;j<16;j++)interval();
assert.equal(+slider.value,16);assert.equal(timer,null);assert($("next").disabled);
""", encoding="utf8")
    subprocess.run([shutil.which("node"), "--single-threaded", str(script)], timeout=20, check=True)
