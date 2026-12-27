"""Make a relocatable experimental controller and verify its two ONNX stages."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import sys

from strategy_v2.package_portable import ROOT, build


def package(root):
    profile=json.loads((root/"selection.json").read_text("utf8"))
    fit=json.loads((root/"fit.json").read_text("utf8"))
    model=(root/"flow.onnx").read_bytes()
    if fit["onnx_sha256"]!=sha256(model).hexdigest() or fit["model_sha256"]!=profile["model_sha256"]:
        raise ValueError("Weights differ from selection")
    files={"models/flow.onnx":model,"flow_profile.json":json.dumps({"profile":profile["candidate"]}).encode()}
    for item in ("flow_live","flow_features","flow_plan","flow_motion_cpu","flow_stream","flow_camera","flow_probe"):
        key="strategy_v2/"+item+".py"
        files[key]=(ROOT.parent/key).read_bytes()
        if key in profile["sha256"] and sha256(files[key]).hexdigest()!=profile["sha256"][key]:
            raise ValueError(key)
    files["vision_net/__init__.py"]=b""
    for name in ("vision/detect.py","vision/example/camera.png","vision/example/calibration.json",
                 "vision_net/infer.py","vision_net/xiangqi11n.onnx","vision_net/xiangqi11n.pt",
                 "vision_net/LICENSE-ultralytics.txt"):
        files[name]=(ROOT.parent/name).read_bytes()
    files["requirements-vision.txt"]=b"-r requirements.txt\nopencv-python-headless\n"
    with TemporaryDirectory() as work:
        tmp=Path(work)
        with ZipFile(build(tmp/"base.zip")) as z:
            for key in z.namelist():
                if key!="SHA256SUMS":
                    files[key]=z.read(key)
        files["README.md"]=(ROOT/"FLOW_DEPLOY.md").read_bytes()+b"\n\n"+files["README.md"]
        files["SHA256SUMS"]="".join(f"{sha256(v).hexdigest()}  {k}\n" for k,v in sorted(files.items())).encode()
        with ZipFile(tmp/"release.zip","x",ZIP_DEFLATED) as archive:
            for key,v in files.items():
                archive.writestr(key,v)
        with ZipFile(tmp/"release.zip") as z:
            z.extractall(tmp/"isolated")
        subprocess.run([sys.executable,"-I","-c",CHECK],cwd=tmp/"isolated",check=True)
        result=subprocess.run([sys.executable,"-m","strategy_v2.flow_camera","--device","cpu"],
                              cwd=tmp/"isolated",text=True,capture_output=True,check=True)
        example=json.loads(result.stdout)
        save_example=root/"image_check.json"
        save_example.write_text(json.dumps(example,indent=2),encoding="utf8")
        print("Image to command", example["pieces"],example["command"]["intent"])
        with (root/"flow_active.zip").open("xb") as dst:
            dst.write((tmp/"release.zip").read_bytes())


CHECK="""
from pathlib import Path
import sys, hashlib
sys.path.insert(0,str(Path.cwd()))
for name in ("torch","warp","mujoco","mujoco_warp","win_lab","cv2"):
    sys.modules[name]=None
for line in Path("SHA256SUMS").read_text().splitlines():
    digest,f=line.split("  ")
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
exec(Path("README.md").read_text("utf8").split('```python')[1].split('```')[0])
assert command['phase']=='regulation'
import math
for side in ("red","white"):
    bot=FlowLivePolicy(side,profile=profile,active_look=side=="white")
    loop=SensorLoop(bot)
    for i in range(120):
        t=.15*i
        loop.pose(t,(500.+i*6. if side=="red" else 2500.-i*6.,1000.))
        if i==0 or (3*i)//4!=(3*i-3)//4:
            loop.camera(t,packet)
        loop.radar(t,(2150.-3*i,1100.))
        result=loop.tick(t)
        assert 0<=result["intent_id"]<6 and len(result["utilities"])==6
        assert math.hypot(result["vx_m_s"],result["vy_m_s"])<.651
    assert loop.tick(19.)["action"]=="stop"
    loop.reset(golden=True)
    loop.camera(0.,packet)
    loop.pose(0.,(1400.,900.))
    assert loop.tick(0.)["phase"]=="golden"
    assert loop.tick(60.)["action"]=="stop"
print("Standalone ONNX controllers and stream checks passed")
"""


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT/"results"/"flow")
    package(p.parse_args().root)
