"""No CAD runtime is needed to check the archived geometry and rerun CPU samples."""
from . import replay as r,alignment as a,goal as g
import numpy as np
import xml.etree.ElementTree as ET
import json
import pytest


def read(name):
    return json.loads((r.HERE/name).read_text("utf8"))


def lines(name):
    return [json.loads(x) for x in (r.HERE/name).read_text("utf8").splitlines()]


def test_real_lower_edge_and_archive():
    assert r.width.profile()["sha256"]==read("summary.json")["stock_cad"]
    m=r.mj.MjModel.from_xml_string(r.xml("M294"))
    earlier=json.loads((r.HERE.parent/"contact_fit"/"width_results.json").read_text("utf8"))
    scene=next(s for s in earlier["cases"] if s["case"]=="row3" and s["offset_mm"]==12)
    val=r.width.run(m,scene["initial_xy_mm"])
    np.testing.assert_allclose(val["delta_xy_mm"],scene["results"]["panels294"]["delta_xy_mm"],atol=.02)


def test_convex_edges():
    for k,(w,rad) in r.SHAPES.items():
        m=r.mj.MjModel.from_xml_string(r.xml(k))
        assert m.ngeom==(52 if rad is None else 44)
        d=r.mj.MjData(m)
        r.mj.mj_forward(m,d)
        extents=[]
        for i in np.flatnonzero(m.geom_bodyid==1):
            j=m.geom_dataid[i]
            a=m.mesh_vertadr[j]
            p=m.mesh_vert[a:a+m.mesh_vertnum[j]]
            v=(p@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i])*1000
            extents.append(v)
        full=np.concatenate(extents)
        np.testing.assert_allclose(full.min(axis=0),[-w/2,-w/2,3],atol=.001)
        np.testing.assert_allclose(full.max(axis=0),[w/2,w/2,49],atol=.001)
        if rad is not None and rad>0:
            assert rad*(1-np.cos(np.pi/64))<.003


def test_alignment_and_risk():
    m=r.mj.MjModel.from_xml_string(r.xml("L297"))
    centered=a.simulate("L297",m,True,0)
    shifted=a.simulate("L297",m,True,3)
    assert min(centered["near_dx_mm"])>200 and min(centered["far_dx_mm"])>200
    assert min(shifted["near_dx_mm"])>300 and max(shifted["far_dx_mm"])<151
    assert shifted["advance200"]<centered["advance200"]


def test_clearance_and_launch_box():
    assert a.clearance(297,297,0)==1.5
    assert a.clearance(297,297,.2,.5,.25)>0
    assert a.clearance(297,297,-.3,.5,.25)<0
    assert a.clearance(298,298,.1,.5,.25)<0
    for invalid in (-1,float("inf"),float("nan")):
        with pytest.raises(ValueError):
            a.clearance(invalid,297,0)


def test_archived_sweeps():
    all_rows=lines("results.jsonl")
    summary=read("summary.json")
    assert len(all_rows)==summary["rollouts"]==728
    for k in r.SHAPES:
        rows=[s for s in all_rows if s["variant"]==k]
        assert [(s["band"],s["kind"],s["outer_y"]) for s in rows]==list(r.trials())
        assert r.summarize(rows)==summary["summary"][k]
    assert len(read("alignment.json")["rollouts"])==56


def test_strict_goal_boundaries_and_replay():
    p=np.array([[2.6335,1],[2.65,1],[2.9665,1],[2.91,1.2665],[2.91,.7335]])
    assert (g.entering(p)>0).tolist()==[False,True,False,False,False]
    m=r.mj.MjModel.from_xml_string(r.xml("L297"))
    test=next(g.scenes())
    b=g.run(m,test,3)
    archived=next(s for s in lines("goal_results.jsonl") if s["id"]==0 and s["shift"]==3 and s["model"]=="L297")
    np.testing.assert_allclose(archived["final_mm"],b["final_mm"],atol=.03)
    assert archived["both_pts"]==b["both_pts"]


def test_paired_points():
    actual=lines("goal_results.jsonl")
    scores=read("goal_summary.json")
    assert len(actual)==scores["rollouts"]==960
    assert list(g.scenes())==read("goal_starts.json")
    for k in g.VARIANTS:
        for shift in g.SHIFTS:
            blocks=[s for s in actual if s["model"]==k and s["shift"]==shift]
            assert [s["id"] for s in blocks]==list(range(80))
            for scenario in ("one","both"):
                rows=[s for s in blocks if s["scenario"]==scenario]
                assert len(rows)==40
                p=scores["summary"][scenario][k+"_"+str(shift)]
                assert np.mean([s["both_pts"] for s in rows])==p["both_pts"]["mean"]
                for s in rows:
                    assert (np.dot(s["goal_a"],[10,3,1])+np.dot(s["goal_b"],[5,3,1]))==s["both_pts"]


def test_external_geometry_and_templates():
    q=read("inspection.json")
    assert not q["stock_holes_measured"]
    for k,report in q["assembly"].items():
        contours=read("print_check.json")[k]
        assert len(contours)==5 and all(t["max_contact_error_mm"]<.001 and
                                         t["D54_d32_marker_gap_mm"]>1 for t in contours)
        assert report["envelope_mm"][:2]==[int(k[1:])]*2
        assert report["skirt_gap_mm"]==3 and max(report["envelope_mm"])<300
        assert report["views"]["D54"]["roi_shadow_mm2"]==0
        assert all(x["center_in_roi"] and x["center_visible"] for x in report["views"]["D54"]["contact"])
        for key in (k,k+"_sample"):
            p=q["parts"][key]
            assert p["watertight"] and p["layers_checked"]==230 and p["min_area_mm2"]>0
            assert abs(p["step_volume_mm3"]-p["stl_volume_mm3"])<.1+p["step_volume_mm3"]*.001
            for directory,ext in (("step","step"),("stl","stl")):
                assert (r.HERE/directory/(key+"."+ext)).stat().st_size>5000
    for name in ("one","both"):
        root=ET.parse(r.HERE/f"layout_{name}_A3.svg").getroot()
        assert root.attrib["width"]=="297mm" and root.attrib["height"]=="420mm"
        assert len(root.findall(".//{*}circle[@r='33.5']"))==15


def test_error_grid_and_terminal_bounds():
    from . import error_sweep as e, margins
    z=e.errors()
    np.testing.assert_allclose(z.mean(axis=0),[0,0],atol=1.e-12)
    np.testing.assert_allclose(z.T@z/40,np.eye(2),atol=1.e-12)
    pairs=lines("error_pairs.jsonl")
    assert len(pairs)*2==read("error_summary.json")["rollouts"]==2560
    assert e.summarize(pairs)==read("error_summary.json")["summary"]
    assert margins.summarize(pairs)==read("terminal_bounds.json")
    for row in pairs:
        assert row["shift_mm"]==pytest.approx(float(z[row["id"]%40]@[row["det_mm"],row["ctl_mm"]]))
        lo,hi=margins.interval(row,1.0005)
        assert lo<=row["models"]["L297"]["both_pts"]-row["models"]["M294"]["both_pts"]<=hi
