"""Synthetic D/GMR callbacks and projected roof markers only. No devices."""
import csv
import json
import struct
import pytest

from hardware_v3.stop.dryrun import T0, wire
from . import dryrun, grip


def example(root, wheel="stock", face="L", profile="stop", pieces=0, dual=False):
    run = f"{face}-{profile}-{pieces}-{wheel}"
    folder = root/run
    paths = dryrun.trial(folder, face=face, one=True,dual=dual)
    reverse = profile == "reverse"
    rows = [json.loads(line) for line in paths["body"].read_text().splitlines()]
    body = [rows[0]]
    a,b = grip.CMD[face]
    for item in rows[1:-1]:
        body.append(item)
        if item["kind"] != "tx":
            continue
        stamp = item["sent_ns"]
        sec = (stamp-T0)/1e9
        speed = 0 if sec >= 2.5 else (-60 if reverse and sec < 1 else 60)
        item["wire"] = wire(struct.pack(">BBBhhh",0x7b,0,0,a*speed,b*speed,0)).hex()
        value = round(speed*(1.2 if wheel == "stock" else 1.05))
        packet = wire(bytes([0x7b,0])+struct.pack(">9hH", a*value,b*value,0,0,0,0,0,0,0,12000))
        body.append(dict(kind="feedback", received_ns=stamp, wire=packet.hex()))
    body.append(dict(kind="end",events=len(body)-1,clean=True))
    paths["body"].write_text("".join(json.dumps(r)+"\n" for r in body))
    if reverse:
        top = grip.read(paths["log"])
        for item in top["events"]:
            sec = (item["sensor_ns"] + 500000 - T0)/1e9
            shift = (100 - 120*min(sec,1.))*1700./(2400-260)
            for coord in item["corners"]["4"]:
                coord[0] += shift
        paths["log"].write_text(json.dumps(top))
    if pieces:
        settings = grip.read(paths["settings"])
        settings["mode"] = "fixed_push"
        paths["settings"].write_text(json.dumps(settings))
        top = grip.read(paths["log"])
        timeline = dict(schema=1, source="synthetic", boot=top["boot"], clock=top["clock"],
                        sync=settings["sync"], readout_ns=0, run_id=top["run_id"],
                        video_sha256=None, pieces=pieces,
                        events=[dict(frame=i,sensor_ns=f["sensor_ns"],exposure_us=f["exposure_us"],
                                     level=f["level"],count=pieces) for i,f in enumerate(top["events"])])
        trace = folder/"contact.json"
        trace.write_text(json.dumps(timeline))
    row = dict.fromkeys(grip.CONDITIONS, "fixture")
    row.update(pair=run.rsplit("-",1)[0], wheel=wheel, run_id="SYN-"+run, face=face,
               profile=profile, pieces=str(pieces), mass_g="2100", encoder_scale="1",
               encoder_error_mm_s="1", advanced200=str(pieces) if pieces else "",
               fixed_checked="yes", contact_checked="yes" if pieces else "empty")
    row.update({k:str(paths[k].relative_to(root)) for k in grip.PATHS})
    row["load_trace"] = str(trace.relative_to(root)) if pieces else ""
    return row


def test_template(tmp_path):
    target = tmp_path/"pairs.csv"
    grip.template(target,2)
    with target.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 80 and rows[0]["wheel"] != rows[40]["wheel"]
    assert len({r["run_id"] for r in rows}) == len(rows)
    assert {r["face"] for r in rows} == set("FBLR")
    with pytest.raises(FileExistsError):
        grip.template(target,1)


def test_free_response_matches_mujoco():
    import mujoco as mj
    from hardware_v3.contact_fit.width import drive, width_mjcf
    m = mj.MjModel.from_xml_string(width_mjcf("box294",cad={"full_width":294}))
    for profile, initial, target in (("stop",.3,0.),("reverse",-.38,.38)):
        data = mj.MjData(m)
        data.qpos[:4] = (1.,1.,2.8,.2)
        data.qvel[0] = initial
        for i,q in enumerate(data.qpos[4:].reshape(32,3)):
            q[:2] = (.35+.25*(i%8), .2+.10*(i//8))
        metrics = dict(approach_ground_mm_s=abs(initial)*1000,
                       commands_mm_s=[initial*1000,target*1000])
        for i in range(1,401):
            drive(m,data,target)
            mj.mj_step(m,data)
            assert data.ncon==0
            if i in (30,60):
                metrics["signed_mm_"+str(5*i)]=(data.qpos[0]-1)*1000
        metrics["stop_final_mm"]=(data.qpos[0]-1)*1000
        result=grip.model_gap(profile,0,metrics)
        assert len(result["sim_mm"])==(1 if profile=="stop" else 2)
        assert max(map(abs,result["observed_minus_sim_mm"].values()))<1e-6
        assert grip.model_gap(profile,1,metrics)["status"]=="loaded_no_free_model"


@pytest.mark.parametrize("face", list("FBLR"))
def test_loaded_pair(tmp_path,face):
    sheet = tmp_path/"sheet.csv"
    with sheet.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,grip.FIELDS)
        writer.writeheader()
        for wheel in grip.WHEELS:
            writer.writerow(example(tmp_path,wheel,face,pieces=5))
    result = grip.batch(sheet,.2,10,5)
    json.dumps(result,allow_nan=False)
    assert result["evidence"] == "synthetic_only"
    assert not result["fan_authorized"] and not result["motion_authorized"]
    assert len(result["missing_cells"]) == 19
    m = result["runs"][0]["metrics"]
    assert m["stop_final_mm"] == pytest.approx(12.,abs=.05)
    assert m["slip_proxy"] == pytest.approx(1-60/72,abs=.001)
    assert m["encoder_above_ground_band"]
    d = result["comparisons"][0]["silicone_minus_stock"]
    assert d["advanced200"] == 0
    assert d["encoder_minus_ground_mm_s"] == pytest.approx(-9.,abs=.01)


@pytest.mark.parametrize("face", list("FBLR"))
def test_signed_reversal(tmp_path,face):
    row = example(tmp_path,face=face,profile="reverse")
    m = grip.analyze(tmp_path,row)["metrics"]
    assert m["signed_mm_300"] == pytest.approx(18.,abs=.05)
    assert m["prior_mm_s"] == pytest.approx(-60.,abs=.05)
    assert "stop_peak_mm" not in m


def test_audit_boundaries(tmp_path):
    row = example(tmp_path)
    a = grip.analyze(tmp_path,row)
    b = grip.analyze(tmp_path,example(tmp_path,"silicone"))
    with pytest.raises(ValueError, match="mixed"):
        grip.compare([a,dict(b,source="pi")],.2,10,5)
    with pytest.raises(ValueError, match="duplicate"):
        grip.compare([a,dict(b,sha256=a["sha256"])],.2,10,5)
    with pytest.raises(ValueError, match="missing paired"):
        grip.compare([a],.2,10,5)
    changed = dict(b,metrics=dict(b["metrics"],approach_ground_mm_s=35))
    result = grip.compare([a,changed],.2,10,5)
    delta = result["comparisons"][0]["silicone_minus_stock"]
    assert "stop_final_mm" not in delta and "approach_ground_mm_s" in delta
    result = grip.compare([a,dict(b,mass_g=2200)],.2,10,5)
    assert result["comparisons"][0]["excluded"] == ["mass"]
    assert not result["groups"]
    with pytest.raises(ValueError,match="load mismatch"):
        grip.analyze(tmp_path,dict(row,pieces="5",contact_checked="yes",advanced200="3"))
    path = tmp_path/row["body"]
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events = [v for v in events if v["kind"] != "feedback"]
    events[-1]["events"] = len(events)-2
    path.write_text("".join(json.dumps(v)+"\n" for v in events))
    with pytest.raises(ValueError,match="heartbeat"):
        grip.analyze(tmp_path,row)


def test_pi_provenance_and_coverage(tmp_path):
    row = example(tmp_path,pieces=1)
    a = grip.analyze(tmp_path,row)
    b = grip.analyze(tmp_path,example(tmp_path,"silicone",pieces=1))
    b["metrics"]["approach_duration_s"] += .01
    item = grip.compare([a,b],.2,10,5)["comparisons"][0]
    assert "advanced200" not in item["silicone_minus_stock"]
    assert not item["duration_within_1ms"]
    p = tmp_path/row["body"]
    rows = p.read_text().splitlines()
    rows[0] = json.dumps(dict(json.loads(rows[0]),source="pi"))
    p.write_text("\n".join(rows)+"\n")
    with pytest.raises(ValueError,match="synthetic markers"):
        grip.analyze(tmp_path,row)
    a.update(source="pi",video_sha256="duplicate")
    b.update(source="pi",video_sha256="duplicate")
    with pytest.raises(ValueError,match="duplicate witness"):
        grip.compare([a,b],.2,10,5)
    b["video_sha256"] = "different"
    with pytest.raises(ValueError,match="overlapping"):
        grip.compare([a,b],.2,10,5)


@pytest.mark.parametrize("case", ("loss_before", "loss_braking", "unknown", "gap", "no_trace"))
def test_preserve_loss_without_mismatched_traction_claim(tmp_path,case):
    stock = example(tmp_path,pieces=15)
    other = example(tmp_path,"silicone",pieces=15)
    stock["advanced200"] = "11"
    path = tmp_path/stock["load_trace"]
    log = grip.read(path)
    for f in log["events"]:
        ms = (f["sensor_ns"]-T0)/1e6
        if case == "loss_before" and ms > 1800 or case == "loss_braking" and ms > 2700:
            f["count"] = 11
        if case == "unknown" and 2100 < ms < 2200:
            f["count"] = None
    if case == "gap":
        del log["events"][110:118]
        for i, f in enumerate(log["events"]):
            f["frame"] = i
    if case == "no_trace":
        del stock["load_trace"]
    path.write_text(json.dumps(log))
    rows = [grip.analyze(tmp_path,r) for r in (stock,other)]
    result = grip.compare(rows,.2,10,5)
    item = result["comparisons"][0]
    assert item["outcomes"]["stock"]["advanced200"] == 11
    assert item["silicone_minus_stock"]["advanced200"] == 4
    assert not item["load_matched_braking"] and len(result["missing_cells"]) == 20
    assert "stop_final_mm" not in item["silicone_minus_stock"]
    assert ("slip_proxy" in item["silicone_minus_stock"]) == (case == "loss_braking")
    if case == "loss_before":
        assert rows[0]["load_review"]["approach"]["min_count"] == 11


def test_trace_binding_and_timebase(tmp_path):
    row = example(tmp_path,pieces=5)
    path = tmp_path/row["load_trace"]
    log = grip.read(path)
    for change, error in ((dict(boot="wrong"),"shared clock"),
                          (dict(video_sha256="wrong"),"identity"),
                          (dict(source="pi"),"session mismatch")):
        path.write_text(json.dumps(dict(log,**change)))
        with pytest.raises(ValueError,match=error):
            grip.analyze(tmp_path,row)
    log["events"][0]["count"] = 6
    path.write_text(json.dumps(log))
    with pytest.raises(ValueError,match="load count"):
        grip.analyze(tmp_path,row)


def test_independent_video_clock(tmp_path):
    row = example(tmp_path,pieces=5,dual=True)
    result = grip.analyze(tmp_path,row)
    review = result["load_review"]
    assert review["clock"]["mode"] == "optical"
    assert review["approach_full"] and review["braking_full"]
    assert review["approach"]["window_ns"][1] == T0 + 2500000000


def test_y8_to_grip(tmp_path):
    """Drive the full offline path with synthetic pixels plus the D-encoding fixture."""
    import cv2
    import numpy as np
    from hardware_v3.stop import witness
    from hardware_v3.stop.overhead import dictionary, lens_hash
    row = example(tmp_path,face="F",pieces=5)
    folder = (tmp_path/row["log"]).parent
    lens = grip.read(tmp_path/row["lens"])
    lens["profile"]["size"] = [728,544]
    for key in ("K","rectified_K"):
        cam = np.array(lens[key],float)
        cam[:2] *= .5
        lens[key] = cam.tolist()
    (tmp_path/row["lens"]).write_text(json.dumps(lens))
    cfg = grip.read(tmp_path/row["settings"])
    cfg["analysis"].update(reference_error_mm=5.,pre_duration_s=.7,rest_duration_s=.8)
    cfg["optics"].update(minimum_side_px=10.,max_side_error_mm=10.,max_anchor_error_mm=10.)
    (tmp_path/row["settings"]).write_text(json.dumps(cfg))
    saved = grip.read(tmp_path/row["log"])
    archive = dict(saved,profile=lens["profile"],lens=lens_hash(lens),events=[])
    raw = folder/"raw.y8"
    with raw.open("xb") as out:
        # 25 Hz keeps three samples even at the one-sided end of the default
        # 160 ms velocity window. Keep the original 55 ms frame-gap check.
        for item in saved["events"][::2]:
            gray = np.full((544,728),255,np.uint8)
            for tag,q in item["corners"].items():
                x,y = np.round(np.asarray(q[0])/2).astype(int)
                size = round((q[1][0]-q[0][0])/2)
                gray[y:y+size,x:x+size] = cv2.aruco.generateImageMarker(dictionary(),int(tag),size)
            out.write(gray.tobytes())
            entry = {k:item[k] for k in ("sensor_ns","seq","exposure_us","received_ns")}
            archive["events"].append(dict(entry,saved_ns=item["processed_ns"]))
    witness.finalize(folder,archive,None,25)
    top = witness.decode(folder,lens)
    row["witness"] = str(raw.relative_to(tmp_path))
    (tmp_path/row["log"]).write_text(json.dumps(top))
    trace = witness.annotation(top,cfg,5)
    for e in trace["events"]:
        e["count"] = 5
    (tmp_path/row["load_trace"]).write_text(json.dumps(trace))
    result = grip.analyze(tmp_path,row)
    assert result["video_sha256"] == top["raw_sha256"]
    assert result["load_review"]["approach_full"] and result["load_review"]["braking_full"]
    trace["events"].pop()
    (tmp_path/row["load_trace"]).write_text(json.dumps(trace))
    with pytest.raises(ValueError,match="frame order"):
        grip.analyze(tmp_path,row)


def test_current_template_matches_generator(tmp_path):
    from pathlib import Path
    sample = Path(grip.__file__).with_name("grip_template.csv")
    generated = tmp_path/"pairs.csv"
    grip.template(generated,1)
    assert sample.read_text("utf-8") == generated.read_text("utf-8")


def test_stationary_plateau_is_not_braking(tmp_path):
    rows = []
    for wheel in grip.WHEELS:
        row = example(tmp_path,wheel=wheel,face="F")
        path = tmp_path/row["log"]
        log = grip.read(path)
        for frame in log["events"]:
            frame["corners"]["4"] = log["events"][0]["corners"]["4"]
        path.write_text(json.dumps(log))
        run = grip.analyze(tmp_path,row)
        assert run["metrics"]["approach_status"] == "zero_not_excluded"
        assert run["metrics"]["stop_final_mm"] is None
        assert run["metrics"]["encoder_above_ground_band"]
        assert run["arena_gap"]["status"] == "unresolved_approach"
        rows.append(run)
    result = grip.compare(rows,.2,10,5)
    item = result["comparisons"][0]
    assert len(result["missing_cells"]) == 20
    assert not item["incoming_speeds_matched"]
    assert "stop_final_mm" not in item["silicone_minus_stock"]
    assert "slip_proxy" in item["silicone_minus_stock"]


def test_hand_header_excluded(tmp_path):
    row = example(tmp_path)
    p = tmp_path/row["body"]
    rows = p.read_text().splitlines()
    rows[0] = json.dumps(dict(json.loads(rows[0]),stationary={}))
    p.write_text("\n".join(rows)+"\n")
    with pytest.raises(ValueError,match="stationary hand"):
        grip.analyze(tmp_path,row)


@pytest.mark.parametrize("marker",["kind","meta_sha256","raw_sha256","saved_ns"])
def test_unloaded_needs_raw_if_marked(tmp_path,marker):
    row = example(tmp_path)
    path = tmp_path/row["log"]
    top = grip.read(path)
    if marker == "saved_ns":
        top["events"][0]["saved_ns"] = 1
    else:
        top[marker] = "stop_luma"
    path.write_text(json.dumps(top))
    for witness in ("", "fake.mp4"):
        with pytest.raises(ValueError,match="original raw.y8"):
            grip.analyze(tmp_path,dict(row,witness=witness))
