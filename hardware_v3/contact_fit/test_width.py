"""Regression checks for the CPU-only panel replay."""
import json
import sys
import numpy as np
import mujoco as mj
import pytest
from . import width
from .simulation import apply_floor


def model(name):
    return mj.MjModel.from_xml_string(width.width_mjcf(name))


def test_profile_and_real_mesh():
    p = width.profile()
    assert p["nominal_piece_center"] == 180.5
    assert p["corner_gap"] == pytest.approx(.2*np.sqrt(2))
    assert p["mid_gap"] == .3
    assert p["face_span"] == pytest.approx(293.6)
    m = model("panels294")
    assert m.ngeom == 52 and m.nq == 100
    d = mj.MjData(m)
    mj.mj_forward(m,d)
    for i in range(8):
        geom = m.geom(f"red_panel{i}").id
        j = m.geom_dataid[geom]
        a = m.mesh_vertadr[j]
        verts = m.mesh_vert[a:a+m.mesh_vertnum[j]]
        world = (verts@d.geom_xmat[geom].reshape(3,3).T+d.geom_xpos[geom])*1000
        expected = np.array([[x,y*(1 if i%2 else -1),z] for x,y in p["half_xy"] for z in (3,49)])
        for _ in range(i//2):
            expected = expected[:,[1,0,2]]*[-1,1,1]
        assert np.linalg.norm(world[:,None,:]-expected[None,:,:],axis=2).min(axis=0).max()<.001


def test_export(tmp_path, monkeypatch):
    out = tmp_path/"box.xml"
    monkeypatch.setattr(sys,"argv",["width","--export-box",str(out)])
    width.main()
    m = mj.MjModel.from_xml_path(str(out))
    baseline = model("stock300")
    assert m.ngeom==baseline.ngeom==38 and m.nq==baseline.nq==100
    assert np.array_equal(m.body_mass,baseline.body_mass)
    assert np.array_equal(m.geom_bodyid,baseline.geom_bodyid)
    for name in ("red_plate","white_plate"):
        np.testing.assert_allclose(m.geom(name).size,[.147,.147,.030])
    with pytest.raises(FileExistsError):
        width.main()


def test_floor_agrees():
    m = model("box294")
    d = mj.MjData(m)
    d.qvel[4:] = np.linspace(-.3,.3,96)
    apply_floor(m,d,width.MU)
    expected = d.qfrc_applied[4:].copy()
    d.qfrc_applied[:] = 0
    width.drive(m,d,.32)
    np.testing.assert_array_equal(d.qfrc_applied[4:],expected)
    np.testing.assert_allclose(d.qfrc_applied[:4],[1.8*1.8,0,0,0])


def test_real_rollouts():
    for name in width.VARIANTS:
        m = model(name)
        center = width.run(m,[[900,1000]])
        assert center["advance200_ids"]==[0]
        edge = width.run(m,[[900,1181]])
        assert edge["miss_ids"]==([] if name=="stock300" else [0])
        row = next(p for case,y,p in width.cases() if case=="row3" and y==39)
        many = width.run(m,row)
        assert many["miss_ids"]==([] if name=="stock300" else [4,9,14])
        assert many["residual_max_mm_s"]<.1


def test_saved_rollout_completeness():
    report = json.loads((width.HERE/"width_results.json").read_text("utf8"))
    assert report["cad_mm"]["sha256"]==width.profile()["sha256"]
    assert [(x["case"],x["offset_mm"],x["initial_xy_mm"]) for x in report["cases"]]==list(width.cases())
    for case in report["cases"]:
        for v in width.VARIANTS:
            data=case["results"][v]
            assert len(data["delta_xy_mm"])==len(case["initial_xy_mm"])
            assert data["residual_max_mm_s"]<.1
