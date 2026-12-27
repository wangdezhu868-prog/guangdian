import json
import shutil
import subprocess
import pytest

from . import cross_drive as sim, cross_guard as guard, cross_view as view

ROOT=view.ROOT/"matches"


def record(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def test_stop_includes_transport_brake_and_dwell():
    for speed in (0.,.298,.648):
        margin=guard.stop_margin(450.,925.,[speed,0.],[speed,0.],
                                 [round(speed*1000),0],[.65,0.],.65)
        assert (margin>0)==(speed<.6)
    assert 0<guard.stop_margin(450.,925.,[0.,0.],[0.,0.],[0,0],[.65,0.])<147


def test_cross_vehicle_and_actor_audit():
    report=sim.run(ROOT)
    assert len(report["table"])==24 and not report["sent_frames"]
    for k,line in report["table"].items():
        d=record(k)
        assert line["first_294_ms"] is None
        assert len(d["frame_trace"])==2*(len(d["moving_samples"])-1)
        if k.startswith("stand"):
            assert line["offset_mm"]["600"]==[0.,0.]
        if k.endswith("native"):
            assert not line["actions"]
        for i,sample in enumerate(d["moving_samples"]):
            event=sample["motion"]
            if event["guard"]["action"]=="advance":
                assert event["guard"]["margin_mm"]>0
                assert 100<event["guard"]["age_ms"]<=450
                assert d["rows"][i]["policy_use"]["fix"] is None
                assert event["applied"]["vx_m_s"]>0
            if event["guard"]["action"] in ("held","clear","wait"):
                assert event["wire_body"]==[0,0,0]


def test_no_future_evidence_and_no_edited_output():
    d=record("stand_return_tap")
    alt=record("stand_continue_tap")
    assert d["rows"][:5]==alt["rows"][:5]
    assert d["moving_samples"][4]["motion"]==alt["moving_samples"][4]["motion"]
    assert d["moving_samples"][4]["motion"]["guard"]["action"]=="advance"
    assert d["moving_samples"][5]["motion"]["guard"]["action"]=="clear"
    d["moving_samples"][4]["motion"]["applied"]["vx_m_s"]=0.
    with pytest.raises(ValueError,match="motion|odometry"):
        sim.inspect(d)


@pytest.mark.parametrize("budget",[.30,.65])
def test_no_fast_release_on_original_trajectory(budget):
    d=record("stand_return_tap")
    driver=guard.Guard("tap",budget)
    for i in range(5):
        cmd=d["moving_samples"][i]["cmd"]
        result,event=driver.decide(d["rows"][i],cmd,i*150,[.648,0.],[.648,0.],[648,0])
    assert result==cmd and not event["eligible"]
    if budget==.65:
        assert event["margin_mm"]<0
    else:
        assert event["margin_mm"] is None  # Outside the validated speed envelope.


@pytest.mark.skipif(not shutil.which("node"),reason="requires Node")
def test_page_playback(tmp_path):
    html=view.page()
    assert html==(view.ROOT/"replay.html").read_text(encoding="utf8")
    assert "/*payload*/" not in html and "fetch(" not in html
    tmp=tmp_path/"replay.js"
    tmp.write_text("""
const assert=require("node:assert/strict");
const fields={arm:{value:"renew"},rival:{value:"return"},release:{value:"stand"}};
const document={getElementById:k=>fields[k]??={}};
let advance;
function setInterval(fn,ms){assert.equal(ms,600);advance=fn;return 2}
function clearInterval(){advance=null}
"""+html.split("<script>")[1].split("</script>")[0]+"""
assert.equal($("when").textContent,"600 ms");
for(const k of ["stand","rolling","free"])for(const m of ["return","continue"])for(const j of ["tap","wait","renew"]){
 $("rival").value=m;$("release").value=k;$("arm").value=j;$("arm").onchange();
 for(let i=0;i<=last;i++){
   $("slider").value=i;$("slider").oninput();
   assert.equal($("when").textContent,pathFor("native")[i].ms+" ms");
   for(const panel of ["base","trial"]){
     assert.ok($(panel).innerHTML.includes("<svg"));
     assert.doesNotMatch($(panel).innerHTML,/undefined|NaN/);
   }
 }
}
$("play").onclick();for(let i=0;i<last;i++)advance();
assert.equal(advance,null);$("prev").onclick();assert.equal(tick,last-1);
$("next").onclick();assert.equal(tick,last);
""",encoding="utf8")
    subprocess.run(["node",str(tmp)],timeout=12,check=True)
