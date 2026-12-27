from hashlib import sha256
import json

from hardware_v3.coast import return_station as st
from hardware_v3.coast import return_screen as s, return_window as w


def test_unseen_paths_without_image_cue():
    archive = json.loads(st.OUT.read_bytes())
    model = st.field.sim.field()
    controls = st.controls(model)
    assert archive["controls"]==controls
    assert len(controls)==48 and len(archive["rows"])==384
    assert all(c["status"]=="rested_in" and c["final_margin_mm"]>0 for c in controls)
    assert st.summarize(archive["rows"])==archive["summary"]
    for r in archive["rows"][::55]:
        for x in st.STATIONS:
            assert st.trial(model,controls[r["i"]],r["arm"],r["due"],r["phase"],x)==r[str(x)]
    for r in archive["summary"].values():
        a,b = r["stations"]["640"],r["stations"]["610"]
        assert b["clean"]==a["clean"]+r["gained"]-r["lost"]


def test_sensitivity_uses_the_same_cases_and_reports():
    report = json.loads(s.OUT.read_bytes())
    parent,rows,inputs = s.prepare()
    assert parent==report["source"]
    assert report["variants"]==s.VARIANTS
    assert report["rows"]["nominal"]==[s.compact(r) for r in rows]
    assert report["physical_rollouts"]==3618
    assert set(report["rows"])==set(s.VARIANTS)
    model,rig = s.b.field.sim.field(),s.b.return_view.ReturnView()
    for name,group in report["rows"].items():
        assert [(s.key(r),r["arm"],r["due"]) for r in group]==[(s.key(r),r["arm"],r["due"]) for r in rows]
        assert s.report(group)==report["summary"][name]
        if name in ("station610","phase10","brake_L","interval150","shift_minus5"):
            r = rows[1]
            z,_ = s.replay(model,rig,inputs[s.key(r)],r,name)
            assert z==group[1] and s.b.field.sw.TARGET==640


def test_approach_sweep_agrees_with_original_clocks_and_scores():
    a = json.loads(s.b.OUT.read_bytes())
    d = json.loads(w.OUT.read_bytes())
    assert d["source"]==sha256(s.b.OUT.read_bytes()).hexdigest()
    assert len(d["free"])==48*4
    assert max(e["position_error_mm"] for e in d["free"])<1.e-6
    assert max(e["velocity_error_m_s"] for e in d["free"])<1.e-9
    assert max(e["final_error_mm"] for e in d["free"])<=.0001
    assert d["physical_rollouts"]==sum(len(z["paths"]) for rows in d["rows"].values() for z in rows)
    assert len(d["rows"])==len(w.GRID)
    for station,arm,layout,lead in w.GRID:
        label = f"{station}_{arm}_{layout}_{lead}"
        rows = d["rows"][label]
        ref = [r for r in a["rows"] if r["layout"]==layout and r["arm"]==arm]
        assert len(rows)==len(ref)==96
        assert w.visibility(rows)==d["summary"][label]["sight"]
        assert s.b.summarize(rows,w.NAMES)==d["summary"][label]["scores"]
        for r,z in zip(ref,rows,strict=True):
            assert s.key(r)==s.key(z)
            w.compare(r,z,lead,station)
            assert set(z["votes"])==set(w.NAMES)
            for v in z["votes"].values():
                if v["path"]!="hold":
                    assert z["resume"]<=v["command"] and v["capture"]+85<=v["command"]<=v["capture"]+150


def test_longer_view_has_no_true_id_or_early_trigger():
    model = s.b.field.sim.field()
    rig = s.b.return_view.ReturnView()
    inputs,_ = s.b.sources()
    group = json.loads(w.OUT.read_bytes())["rows"]["640_release_decoy_150"]
    r = next(z for z in group if z["votes"]["long_visible_track"]["path"]!="hold")
    ctrl = w.entry.entry(inputs[s.key(r)],150)
    selector = s.b.target.Selector("track",max_x_mm=3000.)

    def sense(t,car,disks):
        seen = s.b.observe(rig,car,disks)["visible"]
        points = [disks[i] for i in reversed(seen)]
        return selector.step(s.b.target.Frame.from_centres(t,t+85,car,points))

    z = s.b.field.run(model,ctrl,r["arm"],r["due"],s.b.clutter("decoy",ctrl),sense)
    assert s.b.result(z)==r["paths"][r["votes"]["long_visible_track"]["path"]]
    assert z["decision"]["ms"]==r["votes"]["long_visible_track"]["command"]
