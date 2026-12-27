"""Regenerate the source-only offline CPU bundle from the verified full project."""
from __future__ import annotations
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from .transfer import contract,field_mjcf

HERE=Path(__file__).resolve().parent
HW=HERE.parent
SOURCE_FILES=["analysis.py","tracking.py","dryrun.py","capture.py","transfer.py","test_coast_io.py"]
SHARED={"stop/log.py":{"CLOCK","boot_id","ns","check","stamp"},
        "stop/overhead.py":{"GROUND","UNITS","dictionary","detector","marks","center","Bench","lens_hash"}}


def shared():
    code=["from __future__ import annotations","import time,math","from pathlib import Path",
          "from hashlib import sha256","import cv2","import numpy as np"]
    for path,wanted in SHARED.items():
        source=(HW/path).read_text(encoding="utf-8-sig")
        got=set()
        for node in ast.parse(source).body:
            name=None
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):name=node.targets[0].id
            elif isinstance(node,(ast.ClassDef,ast.FunctionDef)):name=node.name
            if name in wanted:
                code.append(ast.get_source_segment(source,node))
                got.add(name)
        if got!=wanted:raise ValueError("changed helpers: "+str(got^wanted))
    return "\n\n".join(code)+"\n"


def adapt(name):
    source=(HERE/name).read_text(encoding="utf8")
    source=re.sub(r"(?m)^from hardware_v3\.stop\.(log|overhead) import ","from .shared import ",source)
    source=source.replace("from hardware_v3.field.","from .field.")
    if name=="transfer.py":
        source=source.replace("from win_lab.warp_match import field_mjcf,DT","from .snapshot import field_mjcf,DT,contract")
        tree=ast.parse(source)
        part=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="contract")
        source=source.replace(ast.get_source_segment(source,part),"")
        source=source.replace("BASE=Path(__file__).resolve().parents[2]","")
    return source


SNAPSHOT='''"""Static field, project fingerprints and the locked Euler timebase."""
from pathlib import Path
import hashlib,json
import mujoco as mj
HERE=Path(__file__).resolve().parent
DT=.005

def field_mjcf():
    return (HERE/"field.xml").read_bytes().decode("utf8")

def contract():
    signature=json.loads((HERE/"source.json").read_text(encoding="utf8"))
    if hashlib.sha256(field_mjcf().encode()).hexdigest()!=signature["mjcf_sha256"]:
        raise ValueError("field.xml differs from the frozen factory output")
    if DT!=signature["physics_s"] or mj.__version__!=signature["mujoco_version"]:
        raise ValueError("solver version or timestep mismatch, see requirements.txt")
    return signature
'''


VERIFY='''"""Verify the checked-in source snapshot and reproduce all 23 synthetic trials."""
from pathlib import Path
import argparse,os,hashlib,sys,json,math
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
def check(a,b,where="root"):
    if a==b:return
    if type(a)!=type(b):raise ValueError(where)
    if isinstance(a,dict) and a.keys()==b.keys():
        for k in a:
            if k!="model_digest":check(a[k],b[k],where+"."+k)
    elif isinstance(a,list) and len(a)==len(b):
        for j,(x,y) in enumerate(zip(a,b)):check(x,y,where+"."+str(j))
    elif type(a) is float and math.isclose(a,b,rel_tol=1.e-8,abs_tol=1.e-6):return
    else:raise ValueError(where+" differs")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--keep",type=Path)
    a=p.parse_args()
    entries=json.loads((ROOT/"manifest.json").read_text(encoding="utf8"))
    for name,expect in entries.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expect:
            raise ValueError("file differs: "+name)
    from coast_io.dryrun import suite,write
    expected=json.loads((ROOT/"coast_io/synthetic.json").read_text(encoding="utf8"))
    if a.keep:a.keep.mkdir(exist_ok=False,parents=True)
    actual=suite(a.keep)
    if a.out:write(a.out,actual)
    check(expected,actual)
    bad=[n for n in ("hardware_v3","win_lab","strategy_v2","warp","torch","mujoco_warp") if n in sys.modules]
    if bad:raise RuntimeError("Unexpected modules: "+str(bad))
    print("PASS",len(entries),"files,",len(actual["cases"]),"synthetic runs, exact equality:",actual==expected)
    print("CPU",actual["train"]["signature"]["mujoco_version"],"mu",actual["train"]["selected_mu"],
          "contact sensitivity",actual["train"]["contacts"]["candidate_ratio"])
'''


def package(out):
    payload={}
    def put(name,blob):
        if name in payload:raise AssertionError(name)
        payload[name]=blob.encode() if type(blob) is str else blob
    src=contract()
    if json.loads((HERE/"synthetic.json").read_bytes())["train"]["signature"]!=src:
        raise ValueError("refresh project validation before building")
    put("coast_io/field.xml",field_mjcf())
    put("coast_io/source.json",json.dumps(src,indent=2)+"\n")
    put("coast_io/snapshot.py",SNAPSHOT)
    put("coast_io/shared.py",shared())
    for name in SOURCE_FILES:put("coast_io/"+name,adapt(name))
    for name in ("__init__.py","settings.template.json","synthetic.json"):
        put("coast_io/"+name,(HERE/name).read_bytes())
    put("coast_io/field/__init__.py","")
    for name in ("calibrate.py","session.py","record.py"):
        put("coast_io/field/"+name,(HW/"field"/name).read_bytes())
    for path in ("coast/matrix.csv","coast/disc_A4.svg","stop/markers_A4.svg"):
        put("bench/"+Path(path).name,(HW/path).read_bytes())
    put("verify.py",VERIFY)
    put("requirements.txt","numpy==2.4.4\nscipy==1.18.1\nopencv-python==5.0.0.93\nmujoco-core==4.0.1\n")
    put("requirements-test.txt","-r requirements.txt\npytest==9.2.0\n")
    guide=(HERE/"README.md").read_text(encoding="utf8")
    guide=re.sub(r"<!-- full-project-start -->.*?<!-- full-project-end -->","",guide,flags=re.S)
    guide=guide.replace("hardware_v3.coast_io.","coast_io.").replace("hardware_v3.field.","coast_io.field.")
    guide=guide.replace("hardware_v3/coast_io","coast_io").replace("项目根目录执行","解压根目录执行")
    guide=guide.replace("需要原项目 Python","需要 Python 3.12").replace("沿用[终停夹具](../coast/)","沿用终停夹具")
    guide=guide.replace("合成报告](synthetic.json)","合成报告](coast_io/synthetic.json)").replace(
        "settings.template.json](settings.template.json)","settings.template.json](coast_io/settings.template.json)")
    guide=guide.replace("这里直接导入 win_lab 的 MJCF 工厂，未实例化 DeviceBatch、未启动 Warp。",
                        "解压版使用原工厂导出的 field.xml，无需项目源码。")
    for a,b in [("../coast/","bench/"),("../stop/markers_A4.svg","bench/markers_A4.svg"),
                ("../stop/README.md","README.md"),("../field/README.md","README.md"),
                ("../stop/overhead.py","coast_io/shared.py")]:
        guide=guide.replace(a,b)
    guide=re.sub(r"\[([^]]+)\]\(\.\./\.\./[^)]+\)",r"\1",guide)
    put("GUIDE.md",guide)
    put("README.md",(HERE/"CPU.md").read_bytes())
    for name,content in payload.items():
        if name.endswith(".py"):
            compile(content,name,"exec")
            if re.search(rb"(?m)^\s*(import|from) (win_lab|strategy_v2|hardware_v3|warp|torch|mujoco_warp)",content):
                raise ValueError("external project dependency in "+name)
    put("manifest.json",json.dumps({k:sha256(v).hexdigest() for k,v in sorted(payload.items())},indent=2)+"\n")
    with ZipFile(out,"x") as arc:
        for name,value in sorted(payload.items()):
            entry=ZipInfo(name,(2020,1,1,0,0,0))
            entry.compress_type=ZIP_DEFLATED
            arc.writestr(entry,value)
    print(len(payload),"files",out.stat().st_size,"bytes",sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"coast_cpu.zip")
    package(p.parse_args().out)
