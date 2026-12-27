"""Add the adaptive ONNX runner, read-only gold probe and D54 to the portable lab."""
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import subprocess,json,sys
from strategy_v2.feint_package import checksums

HOME=Path(__file__).resolve().parents[1]
S=HOME/"strategy_v2"
V=HOME/"rival_vision"
OUT=S/"results"/"adapt"
OLD=S/"results"/"gain"
README="""# Mini 麦轮版 · 对手反应与 D54 近摄实验包

从本目录运行。先看 [接线与执行](使用说明.md)、[双镜头相机桥](hardware_v3/near/README.md)、[相机标定和帧记录](hardware_v3/field/README.md)、[视觉入口](rival_vision/README.md)。实验沿用原车四安装孔待实测。没有电机写入。不要按仿真结果自行提高车速。

```powershell
python -m pip install -r requirements.txt
python -m strategy_v2.adapt_verify
python -m hardware_v3.verify_stack
python -m rival_vision.verify
```

第一项离线程序运行一组 D54 像素测试，随后用虚拟测量走红白两种阵营和四种策略，包含停止、跨局重置与金球观察。后两项保留了上一版桌面验收程序。默认 read 和原 PPO 均保留。下方是前一版说明。

"""

def build():
    old=OLD/"mini_mec_vision_lab.zip"
    b=json.loads((OLD/"bundle.json").read_text("utf8"))
    assert sha256(old.read_bytes()).hexdigest()==b["sha256"]
    with ZipFile(old) as z:files={k:z.read(k) for k in z.namelist()}
    assert files.pop("SHA256SUMS")==checksums(files)
    files["README.md"]=README.encode("utf8")+files["README.md"]
    def add(p):
        files[p.relative_to(HOME).as_posix()]=p.read_bytes()
    for p in (HOME/"hardware_v3").rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() not in (".pyc",".exe",".dll",".pyd"):
            add(p)
    for k in ("adapt_live.py","adapt_verify.py","adapt_plan.py","adapt_joint.py","g5_watch.py","g5_option.py","results/g5/probe.json",
              "results/g5/watch_sample.json","results/g5/probe_metrics.json"):add(S/k)
    for k in ("README.md","NOTICE.md","near.py","glyph.py","two_views.py","__init__.py","results/near/front.png","results/near/near.png",
              "results/near/study.json","results/glyph2/glyph.onnx","results/glyph2/fit.json",
              "results/glyph2/fresh.json","results/glyph2/check.json"):
        add(V/k)
    for k in ("hold","unseen","audit","crowd"):
        f=V/("results/glyph2/"+k+".json")
        if f.exists():add(f)
    for k in ("adapt.onnx","route.json"):files["models/"+k]=(OUT/"model"/k).read_bytes()
    for k in ("model/holdout.json","model/fit.json","audit.json","review.html","explain.json","first/audit.json"):
        if (OUT/k).exists():add(OUT/k)
    add(S/"opening_live.py")
    for k in ("two.json","lanes.html","lanes.json","lane_rows.json","lanes_near.png","lanes_front.png"):
        add(V/"results"/"glyph2"/k)
    for k in ("plan.json","audit.json"):add(S/"results"/"fork20"/k)
    add(V/"results/glyph2/crowd_near.png")
    add(V/"results/glyph2/crowd_front.png")
    files["使用说明.md"]=(S/"adapt_use.md").read_text("utf8").replace("](../","](").encode("utf8")
    if (S/"results/opening/audit.json").exists():add(S/"results/opening/audit.json")
    for k in ("front.png","n45.png","near.png"):add(V/"results/near"/k)
    files["SHA256SUMS"]=checksums(files)
    with TemporaryDirectory(dir=OUT) as tmp:
        base=Path(tmp)
        with ZipFile(base/"pkg.zip","x",ZIP_DEFLATED) as z:
            for k,body in sorted(files.items()):z.writestr(k,body)
        with ZipFile(base/"pkg.zip") as z:
            assert z.testzip() is None
            z.extractall(base/"verify")
        checks={}
        for name in ("strategy_v2.adapt_verify","hardware_v3.verify_stack","rival_vision.verify"):
            code=("import sys,runpy; from pathlib import Path; sys.path.insert(0,str(Path.cwd()));"
                  "sys.modules.update({i:None for i in ['torch','warp','ultralytics','mujoco','sklearn','scipy']});"
                  "runpy.run_module('"+name+"',run_name='__main__')")
            proc=subprocess.run([sys.executable,"-I","-c",code],cwd=base/"verify",capture_output=True,text=True)
            if proc.returncode:raise RuntimeError(proc.stderr)
            checks[name]=json.loads(proc.stdout.splitlines()[-1])
        dest=OUT/"mini_mec_d54_lab.zip"
        (base/"pkg.zip").replace(dest)
        info=dict(size=dest.stat().st_size,files=len(files),sha256=sha256(dest.read_bytes()).hexdigest(),tests=checks)
        (OUT/"bundle.json").write_text(json.dumps(info,indent=2),"utf8")
        print(info["files"],info["size"],info["sha256"])

if __name__=="__main__":build()
