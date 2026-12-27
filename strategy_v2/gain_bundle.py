"""Portable Minimec camera and forecaster lab. No original training environment."""
from pathlib import Path
import subprocess
import sys
import json
from hashlib import sha256
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from strategy_v2.feint_package import checksums


HOME=Path(__file__).resolve().parents[1]
OUT=HOME/"strategy_v2"/"results"/"gain"
V=HOME/"rival_vision"
README="""# Mini 麦轮版 · 双摄对手识别与战术实验

[打开 240 张对手识别对照](rival_vision/results/viewer.html) · [金球各时段复盘](strategy_v2/results/g4/金球对照.html)。两个页面均可离线打开。

先看[标定台加工](hardware_v3/bench/README.md)、[相机对手识别](rival_vision/README.md)和[定位跟踪](hardware_v3/rival/README.md)。原车安装四孔留待实测。训练和比赛仿真记录留在完整项目中。这里的模型均在仿真或合成数据上训练，未验证实车和树莓派时延。

从总包解压后的根目录运行以下命令。离线联调读取生成的双视角图像，依次运行棋子检测、对手车底中心投影、定位跟踪、策略推理和超时处理。它使用虚拟时间，分别报告耗时。没有串口写入或发车。
 
```powershell
python -m pip install -r requirements.txt
python -m hardware_v3.verify_stack
python -m rival_vision.verify
python -m rival_vision.latency
```

`strategy_v2.gain_live.GainLivePolicy` 的默认配置为 read，gain 和 strike 是实验选项。relative_points_4_8s 为相对常规推进的短时领先指标估计，不能作为全局获胜概率。以下为继承的上一版用法，旧接口仍有效。
"""


def build():
    with ZipFile(HOME/"strategy_v2/results/mind/mind_lab.zip") as z:
        files={k:z.read(k) for k in z.namelist()}
    h=files.pop("SHA256SUMS")
    assert checksums(files)==h
    files["README.md"]=README.encode("utf8")+b"\n"+files["README.md"]
    files["requirements.txt"]=b"numpy\nonnxruntime\nopencv-python-headless\n"
    for folder in ("hardware_v3",):
        for file in (HOME/folder).rglob("*"):
            if file.is_file() and "__pycache__" not in file.parts and file.suffix not in (".pyc",".exe"):
                files[file.relative_to(HOME).as_posix()]=file.read_bytes()
    for k in ("arena.py","localization.py","strategy_v2/gain_live.py","strategy_v2/mind_live.py","strategy_v2/gain_plan.py"):
        files[k]=(HOME/k).read_bytes()
    for src in HOME.glob("*7709066092906025232.pdf"):
        files[src.name]=src.read_bytes()
    files["models/gain.onnx"]=(OUT/"model"/"gain.onnx").read_bytes()
    assert sha256(files["models/gain.onnx"]).hexdigest()==json.loads((OUT/"model"/"fit.json").read_text("utf8"))["onnx"]
    files["rival_vision/__init__.py"]=b""
    for k in ("verify.py","pipeline.py","infer.py","scenes.py","README.md","track_eval.py","evaluate.py"):
        files["rival_vision/"+k]=(V/k).read_bytes()
    for variant in ("v1","v2","paired_cut"):
        for k in ("fit.json","foot.onnx","threshold.json","results.json","tracks.json"):
            files["rival_vision/results/"+variant+"/"+k]=(V/"results"/variant/k).read_bytes()
    for k in ("v1/recovery.json","v2/plan.json","paired_cad.json","paired_mixhold.json"):
        files["rival_vision/results/"+k]=(V/"results"/k).read_bytes()
    for k in ("capture_eval.py","labels.example.csv","NOTICE.md","torchvision-LICENSE.txt","latency.py","results/viewer.html"):
        files["rival_vision/"+k]=(V/k).read_bytes()
    files["strategy_v2/results/g4/金球对照.html"]=(HOME/"strategy_v2/results/g4/金球对照.html").read_bytes()
    for k in ("calibrate.py",):
        if (V/k).exists():files["rival_vision/"+k]=(V/k).read_bytes()
    for k in ("02-组装与分段验收.md","03-小车系统架构.md"):
        p=HOME/"小车资料整理"/k
        if p.is_file():files[p.relative_to(HOME).as_posix()]=p.read_bytes()
    files["SHA256SUMS"]=checksums(files)
    with TemporaryDirectory(dir=OUT) as d:
        base=Path(d)
        with ZipFile(base/"pkg.zip","x",ZIP_DEFLATED) as z:
            for k,body in sorted(files.items()):z.writestr(k,body)
        with ZipFile(base/"pkg.zip") as z:
            assert z.testzip() is None
            z.extractall(base/"verify")
        checks={}
        for name in ("hardware_v3.verify_stack","rival_vision.verify"):
            code=("import sys,runpy; from pathlib import Path; sys.path.insert(0,str(Path.cwd()));"
                  "sys.modules.update({i:None for i in ['torch','warp','ultralytics','mujoco']});"
                  "runpy.run_module('"+name+"',run_name='__main__')")
            proc=subprocess.run([sys.executable,"-I","-c",code],cwd=base/"verify",capture_output=True,text=True)
            if proc.returncode:raise RuntimeError(proc.stderr)
            checks[name]=json.loads(proc.stdout.splitlines()[-1])
        z=OUT/"mini_mec_vision_lab.zip"
        (base/"pkg.zip").replace(z)
        report=dict(size=z.stat().st_size,files=len(files),sha256=sha256(z.read_bytes()).hexdigest(),tests=checks)
        (OUT/"bundle.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(report)


if __name__=="__main__":
    build()
