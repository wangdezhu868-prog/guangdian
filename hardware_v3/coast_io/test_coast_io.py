"""The suite exercises actual CPU MuJoCo and OpenCV. No device or GPU calls."""
import hashlib
import numpy as np
import pytest
from hardware_v3.field.session import write
from .dryrun import session,raster,project,calibration
from .capture import decode
from .analysis import analyze,margin,state
from .transfer import Reference,initialize,fit,evaluate
from hardware_v3.stop.overhead import GROUND,lens_hash


def trial(**kw):
    d,l,c,t=session(**kw)
    return analyze(d,l,c),t


def test_projection_and_free_fit():
    r,t=trial()
    assert abs(r["pin_ns"]-t["pin_ns"])<=17_000_000
    assert r["first_clear_ns"]>r["pin_ns"]
    assert r["coast_fit"]["accepted"]
    assert r["coast_fit"]["continuous_a_over_g"]==pytest.approx(t["mu"],abs=.01)
    assert np.linalg.norm(np.array(r["final_centres_mm"]["4"])-t["final_id4_mm"])<.25
    g=next(g for g in r["goals"]["4"] if g["front_mm"]==960 and g["top_mm"]==128)
    assert g["entered_after_stop"] and g["observed_in_bracket_ns"][0]>=r["pin_ns"]


def test_score_edges():
    for xy in ([913.5,428.],[1246.5,428.],[1000.,161.5],[1000.,694.5]):
        d=margin(xy,880.,128.,33.5)
        assert d==0. and not d>0. and state(d,2.)=="uncertain"
    assert margin([1000.,428.],880.,128.,33.5)>0.


@pytest.mark.parametrize("fault",["setup","clock","origin","run","moved","missing","sensor",
        "shutter","duplicate","rate","slow","profile","extra","angle","incomplete"])
def test_reject(fault):
    d,l,c,_=session(missing=(1,2,3) if fault=="missing" else (),fps=30 if fault=="rate" else 60)
    e=d["events"]
    if fault=="setup":c["setup_id"]=""
    if fault=="clock":d["clock"]="REALTIME"
    if fault=="origin":d["source"]="pi"
    if fault=="run":d["run_id"]="mixed"
    if fault=="moved":
        for f in e:f["corners"]["5"]=(np.array(f["corners"]["5"])+10).tolist()
    if fault=="sensor":e[5]["sensor_ns"]=e[4]["sensor_ns"]
    if fault=="shutter":e[5]["exposure_us"]=200000
    if fault=="duplicate":e[10]["seq"]=e[9]["seq"]
    if fault=="slow":c["optics"]["max_exposure_us"]=120.
    if fault=="profile":d["profile"]=dict(l["profile"],optics="other")
    if fault=="extra":e[12]["corners"]["7"]=e[12]["corners"]["4"]
    if fault=="angle":c["id6"]["yaw_offset_deg"]=13.
    if fault=="incomplete":d["complete"]=False
    with pytest.raises(ValueError):analyze(d,l,c)


def test_real_aruco_raw_stream(tmp_path):
    lens=calibration()
    rng=np.random.default_rng(0)
    q={str(k):project(k,p,0,rng) for k,p in {**GROUND,4:[950.,428.],6:[774.,339.],7:[1110.,428.]}.items()}
    raw=raster(q).tobytes()
    frame=tmp_path/"raw.y8"
    frame.write_bytes(raw)
    write(tmp_path/"metadata.json",dict(schema=1,complete=True,source="synthetic",profile=lens["profile"],
        lens=lens_hash(lens),events=[{"sensor_ns":1234}],raw_sha256=hashlib.sha256(raw).hexdigest()))
    marks=decode(tmp_path,lens)["events"][0]["corners"]
    assert set(marks)==set(q)
    frame.write_bytes(raw[:-1])
    with pytest.raises(ValueError):decode(tmp_path,lens)


@pytest.mark.parametrize("mode,kw,evidence",[
    ("pair",dict(speed=830.,offset=20.),"response"),("wall",dict(speed=780.),"response"),
    ("wall",dict(speed=550.,wall=1240.),"no_hit"),("pair",dict(speed=610.),"no_hit")])
def test_collision_labels(mode,kw,evidence):
    r,t=trial(mode=mode,**kw)
    assert r["coast_fit"] is None and r["collision"]["evidence"]==evidence
    assert (t["impact_ratio"] is not None)==(evidence=="response")
    if evidence=="response":assert r["collision"]["velocity_proxy"]["approximation_only"]


def test_short_window_excluded():
    r,_=trial(mode="pair",speed=710.,second=1050.)
    assert r["collision"]["evidence"]=="response" and r["initial_window"] is None
    with pytest.raises(ValueError):initialize(r)


def test_no_indirect_feedback_to_velocity():
    r,_=trial()
    init=initialize(r)
    r["final_centres_mm"]["4"][0]+=150.
    r["trajectory"]["id4"][-2][0]+=100.
    assert init==initialize(r)


def test_euler_update_on_original_mjcf():
    sim=Reference()
    initial=dict(car=[750.,500.],wall=None,pieces=[dict(xy=[960.,428.],v=[600.,0.],yaw=0.,spin=0.)])
    result=sim.run(initial,.32)
    expected=np.maximum(0.,600.-np.arange(1,130)*.005*9810.*.32)
    assert result[-1,0,0]==pytest.approx(960.+.005*expected.sum(),abs=.00001)
    assert (len(result)-1)%5==0


def test_split_and_frozen_transfer():
    train=[trial(name=str(j),speed=500+50*j,seed=j)[0] for j in range(3)]
    f=fit(train,grid=[.2,.27,.32])
    assert not f["auto_apply"] and f["selected_mu"]==.27
    test,_=trial(name="new",seed=14,split="holdout")
    score=evaluate(f,[test])
    before=score["summary"]["stock"]["free"]["max_piece_error_mm"]
    after=score["summary"]["frozen"]["free"]["max_piece_error_mm"]
    assert after<before
    with pytest.raises(ValueError):fit(train+[test])
    with pytest.raises(ValueError):evaluate(f,train)
    test["raw_sha256"]=train[0]["raw_sha256"]
    with pytest.raises(ValueError):evaluate(f,[test])
