"""Independent artifact checks. No CAD, apparatus, serial, GPU or project simulations."""
from __future__ import annotations
import csv,json,math,struct,re
from zipfile import ZipFile
from hashlib import sha256
from xml.etree import ElementTree
import numpy as np
import cv2
import pytest
from .matrix import ROOT,NAMES
from .probe import compare,synthetic

cv2.setNumThreads(1)


def read(name):return json.loads((ROOT/name).read_text(encoding="utf8"))
def rows(name):
    with (ROOT/name).open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))


def test_all_distances_and_printed_centres():
    data=rows("cases.csv")
    assert len(data)==len({r["case_id"] for r in data})==576
    # OpenCV distance to polygon independently handles both edge and corner regions.
    square=np.float32([[-147,-147],[147,-147],[147,147],[-147,147]])
    unique=set()
    counts={}
    for p in data:
        x,y,g=[float(p[k]) for k in ("x_forward_mm","y_left_mm","gap_mm")]
        unique.add((x,y))
        calc=-cv2.pointPolygonTest(square,(x,y),True)-33.5
        assert abs(calc-g)<3.e-5 and int(p["under100"])==int(g<100)
        assert p["case_id"]==p["face"]+"-"+p["station"]+"-"+format(int(g),"03d")
        assert float(p["camera_frame_right_mm"])==-y and float(p["camera_frame_x_mm"])==x
        sx,sy=float(p["sheet_x_mm"]),float(p["sheet_y_mm"])
        assert 10<sx<200 and 10<sy<287
        n=147.+sx-15.
        tang=sy-(15. if p["sheet"]=="A" else 282.)
        i="FLBR".index(p["face"])
        theta=i*math.pi/2
        ideal=np.array([math.cos(theta)*n-math.sin(theta)*tang,math.sin(theta)*n+math.cos(theta)*tang])
        np.testing.assert_allclose(ideal,[x,y],atol=1.e-7)
        counts[g]=counts.get(g,0)+1
    assert len(counts)==12 and set(counts.values())=={48} and len(unique)==576


def test_continuous_supporting_plane_and_body_rotation():
    meta=read("inspection.json")
    rear=min(meta["parts"][x]["minimum_x"] for x in ("G01","G02"))
    spare=[]
    for case in rows("cases.csv"):
        centre=np.array([float(case[k]) for k in ("x_forward_mm","y_left_mm")])
        radial=centre-np.clip(centre,-147.,147.)
        normal=radial/np.linalg.norm(radial)
        t=math.radians(float(case["outward_axis_from_body_x_deg"]))
        np.testing.assert_allclose(normal,[math.cos(t),math.sin(t)],atol=1.e-7)
        spare.append(normal@centre-147.*np.abs(normal).sum()+rear)
    assert min(spare)==pytest.approx(8.5,abs=1.e-6)


def test_binary_stl_3mf_and_step():
    plate=read("plate.json")
    parts=read("inspection.json")["parts"]
    assert len(parts)==7 and plate["lib3mf_strict"] and plate["warnings"]==0
    assert plate["min_xy_gap_mm"]>=8.
    assert sha256((ROOT/"gap100.3mf").read_bytes()).hexdigest()==plate["sha"]
    with ZipFile(ROOT/"gap100.3mf") as arc:
        node=ElementTree.fromstring(arc.read("3D/3dmodel.model"))
    assert node.get("unit")=="millimeter" and len(node.findall("{*}build/{*}item"))==7
    for n,item in parts.items():
        assert sha256((ROOT/"step"/(n+".step")).read_bytes()).hexdigest()==item["step_sha256"]
        data=(ROOT/"stl"/(n+".stl")).read_bytes()
        assert sha256(data).hexdigest()==item["stl_sha256"]
        count=struct.unpack_from("<I",data,80)[0]
        assert len(data)==84+count*50
        xyz=np.frombuffer(data,dtype=[("n","<3f"),("xyz","<9f"),("a","<u2")],offset=84)["xyz"].reshape(-1,3,3)
        vertices,tri=np.unique(xyz.reshape(-1,3),axis=0,return_inverse=True)
        tri=tri.reshape(-1,3)
        edge=np.vstack([tri[:,[j,(j+1)%3]] for j in range(3)])
        assert np.all(np.unique(np.sort(edge,axis=1),axis=0,return_counts=True)[1]==2)
        assert len(np.unique(edge,axis=0))==3*count
        assert vertices[:,2].min()==0.
        np.testing.assert_allclose(vertices.max(0),item["size_mm"],atol=.02)
        if n.startswith("G03_"):assert vertices[:,0].max()==float(n.split("_")[1])


def test_paper_sizes():
    for name,pages,w,h in (("halves_A4.pdf",2,210,297),("floor_740mm.pdf",1,740,740)):
        buf=(ROOT/name).read_bytes()
        bbox=re.findall(rb"/MediaBox\s*\[([^\]]+)\]",buf)
        assert len(bbox)==pages
        for v in bbox:np.testing.assert_allclose(np.array(list(map(float,v.split())))*25.4/72,[0,0,w,h],atol=.001)


def test_all_optical_rays_against_independent_survey():
    data=rows("rays.csv")
    assert len(data)==len({(p["rig"],p["camera"],p["case_id"]) for p in data})==5760
    known=read("coverage.json")["summary"]
    recovered={}
    for p in data:
        key=p["rig"]
        rig=known[key]
        cam=rig["cameras"][p["camera"]]
        pitch=math.radians(cam["tilt_deg"])
        a=float(p["lens_forward_mm"])
        b=float(p["lens_right_mm"])
        depth=a*math.cos(pitch)+223*math.sin(pitch)
        assert abs(depth-float(p["optical_depth_mm"]))<=.00006
        if depth>0:
            px=960.+960.*b/depth/math.tan(math.radians(51))
            py=540.+540.*(223.*math.cos(pitch)-a*math.sin(pitch))/depth/math.tan(math.radians(33.5))
            assert abs(px-float(p["u_ideal_px"]))<.2 and abs(py-float(p["v_ideal_px"]))<.2
        xy=float(p["face_x_mm"]),float(p["face_left_mm"])
        for name,suffix in (("within","polygon_mm"),("candidate","probe_polygon_mm")):
            covered=cv2.pointPolygonTest(np.float32(cam[suffix]),xy,True)
            if abs(covered)>.0001:
                assert int(p[name])==int(covered>0 and p["clear"]=="1")
        assert 0<=float(p["crop_top_pct"])<=float(p["visible_top_pct"])<=100.
        for g in (p["case_id"][-3:].lstrip("0") or "0","all"):
            for name in ("sensor","within","candidate","margin10","probe_margin10","full_roi"):
                hits=recovered.setdefault((key,g,name),set())
                if int(p[name]):hits.add(p["case_id"])
    for rig,s in known.items():
        assert sha256((ROOT.parent/s["step"]).read_bytes()).hexdigest()==s["source_sha256"]
        for g,c in s["counts"].items():
            for key in ("sensor","within","candidate","margin10","probe_margin10","full_roi"):
                assert c[key]==len(recovered[rig,g,key])


@pytest.mark.parametrize("camera",NAMES)
def test_project_planes(camera):
    o,l,i=synthetic(camera)
    report=compare(camera,o,l,i)["summary"]
    assert report["stock"]["near_covered"]==5
    assert report["T31"]["near_covered"]==11 and report["T31"]["passes_10mm_all"]
    assert report["T31"]["max_xy_mm"]<.001
    o[7]["u_undist"]+=100.
    assert not compare(camera,o,l,i)["summary"]["T31"]["passes_10mm_all"]
    o[1]["z_mm"]=0
    with pytest.raises(ValueError):compare(camera,o,l,i)


@pytest.mark.parametrize("bad",["orientation","missing_frame","lens","unknown","not_rectified"])
def test_calibration_refusals(bad):
    o,l,i=synthetic("left")
    if bad=="orientation":o[0]["y_left_mm"]*=-1
    if bad=="missing_frame":i["frames"].pop()
    if bad=="lens":l["reject"]=["bad_lens"]
    if bad=="unknown":o[5]["camera"]="rear"
    if bad=="not_rectified":i["rectified_K"]=[]
    with pytest.raises(ValueError):compare("left",o,l,i)


def test_simulation_and_cad_are_independent():
    expected=rows("cases.csv")
    actual=rows("comparison.csv")
    assert len(expected)==len(actual)==576
    for ref,v in zip(expected,actual):
        assert v["case_id"]==ref["case_id"]
        x,y=sorted([abs(float(ref[t])) for t in ("x_forward_mm","y_left_mm")],reverse=True)
        f=x-147.
        assert int(v["g11_no_miss_unblocked"])==int(f>0 and y<=f*.90040404 and math.hypot(f,y)<=1350.)
    boundary=[p for p in actual if p["gap_mm"]=="99"]
    assert [sum(int(p[key]) for p in boundary) for key in ("g11_no_miss_unblocked","Q31_within","Q31_candidate")]==[12,0,36]
