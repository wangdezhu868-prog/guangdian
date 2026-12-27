"""Offline tests: real image decoding, native CPU MuJoCo and synthetic readings."""
import numpy as np
import pytest
from hardware_v3.field.session import read,write
from hardware_v3.force import analysis,dryrun
from . import fit,simulation,audit


def make_case(root):
    p=root/"original"
    dryrun.generate(p)
    stages=read(p/"stages.json")
    cal=analysis.fit(stages)
    cal["source_sha256"]=fit.digest(p/"stages.json")
    write(root/"cal.json",cal)
    manifest=dict(piece_id="mock-disk",surface_id="generated",piece_mass_g=40.,mass_error_g=.1,
        single_piece=True,blank_marker_on_rigid_base=True,level_surface=True,adc_lag_ms=0.,
        calibration="cal.json",lens_model="original/lens.json",stages="original/stages.json",pairs=[])
    # All inputs are test-only. The same 60 drawings are decoded in each
    # shifted time sequence to exercise missing ID4 rejection and pairing.
    for i,target in enumerate((.098,.10,.102)):
        entry={}
        for j,key in enumerate(("blank","loaded")):
            name=f"{key}_{i}"
            offset=(2*i+j)*20_000_000_000
            run=read(p/"run.json")
            sess=read(p/"camera"/"session.json")
            folder=root/name/"camera"
            folder.mkdir(parents=True)
            sess["origin_ns"]+=offset
            for row in sess["events"]:
                for k in ("sensor_ns","received_ns","copied_ns"):row[k]+=offset
                (folder/row["image"]).write_bytes((p/"camera"/row["image"]).read_bytes())
            write(folder/"session.json",sess)
            run["camera_sha256"]=fit.digest(folder/"session.json")
            run["cal_sha256"]=fit.digest(root/"cal.json")
            for seq in ("empty","final","rows"):
                for row in run[seq]:
                    for k in range(3):row[k]+=offset
                    if seq=="rows" and row[3]<100000:
                        row[3]+=round(-64000*((target if j else 0.)+.004-.64))
            write(root/name/"run.json",run)
            entry[key]=name
        manifest["pairs"].append(entry)
    write(root/"mock.json",manifest)
    return root/"mock.json"


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    return make_case(tmp_path_factory.mktemp("sled"))


def test_link(case):
    r=fit.run_manifest(case,synthetic=True)
    assert r["independent_pairs"]==3
    s=r["synthetic_check_only"]
    assert "measured" not in r and abs(s["net_n"]-.1)<.001
    lo,hi=s["mu_envelope"]
    assert 0<lo<.1/(fit.G*.04)<hi
    # Test the private CPU formulas in memory only, no deployment export.
    coast=simulation.rollout(s["mass_kg"],s["mu_k"],start=.06)
    assert not coast["interrupted"] and abs(coast["initial_drag_n"]-s["net_n"])<.001
    cylinder=audit.cylinder_probe(s["mu_k"],priority=True,kg=s["mass_kg"])
    assert abs(cylinder["mean_drag_n"]-s["net_n"])<.003
    assert len(r["pairs"][0]["blank"]["steady"])>=2
    with pytest.raises(ValueError):simulation.arena_kwargs(r)
    with pytest.raises(ValueError):simulation.export(r,case.parent/"not_created")
    assert not (case.parent/"not_created").exists()
    with pytest.raises(ValueError):fit.run_manifest(case)


def test_quality_stops(case):
    cfg=read(case)
    for key,value in (("single_piece",False),("piece_mass_g",0),("blank_marker_on_rigid_base",False),("pairs",[])):
        p=case.parent/(key+".json")
        write(p,dict(cfg,**{key:value}))
        with pytest.raises(ValueError):fit.run_manifest(p,synthetic=True)
    p=case.parent/"duplicate.json"
    cfg["pairs"][0]["loaded"]=cfg["pairs"][0]["blank"]
    write(p,cfg)
    with pytest.raises(ValueError,match="overlapping"):fit.run_manifest(p,synthetic=True)
    with pytest.raises(ValueError,match="steady"):
        fit.blocks(dict(frames=[dict(state="blocked_candidate",time_ns=i*50_000_000) for i in range(40)]),False)


def test_audit():
    r=audit.audit()
    assert np.isclose(r["cylinder"][1]["floor_disk_mu"],.30)
    assert r["planar"][0]["cpu_30g"]["distance_mm"]>r["planar"][-1]["cpu_30g"]["distance_mm"]
    assert r["gravity"]==[0,0,0]
    assert all(not item["cpu_30g"]["interrupted"] for item in r["planar"])
    assert np.isclose(r["planar"][2]["at_5mm_s"]["force_x_n"],-.03)
