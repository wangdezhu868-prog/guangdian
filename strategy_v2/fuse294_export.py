"""Build a small self-contained CPU replay zip and test both teams with GPU libraries blocked."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from tempfile import TemporaryDirectory
from subprocess import run
import sys,json
from strategy_v2.reserve_pack import digest,checksums,read,ROOT
OUT=ROOT/"results/fuse294"
OLD=ROOT/"results/stable294"
EARLY=ROOT/"results/anticipate294"
NAME="mini294_pilot.zip"
INTRO="""# Mini 麦轮 · 单车 CPU 回放

在压缩包解压后的根目录用 Python 3.11、NumPy 和 ONNX Runtime。已有模型，无需 CUDA。默认只读，无串口操作。每次指定新的输出文件名。

```powershell
python -B -m strategy_v2.pilot294 --team red --sample --out red.jsonl
python -B -m strategy_v2.pilot294 --team white --sample --out white.jsonl
python -B -m strategy_v2.pilot294_check
```

换成实采记录时，把 --sample 改为 --input your.jsonl。请用 [观测格式与时间检查](strategy_v2/whole294_stream.py)。图像需先转换为带时刻的场地坐标棋子数据，坐标单位为毫米。相机、定位、雷达分别记录到达顺序和采样时钟。不能把尚未抵达的帧插到过去决策里。样例是离线合成输入。

每一局输出一行 JSON。route_forecasts 是截至 96 秒每 0.6 秒的对手路线预测。early 是第 36、60、90 秒的行动比较。on_continue 为维持原策略时对方的方向分布。alternatives 按直攻、诱离、逼回防、逼回后换翼排列。p_turn 为相对维持原策略的改向概率，p_occupy_only_after 和 p_vacant_only_after 分别是换招才进入或离开门前区的概率。delta_margin 预测各时点相对维持原策略能增加的净分差。警报包括模拟撞击、顶压或重置。

windows 是 102、105、111 秒的独立建议。105 秒给出两步暂定路线，111 秒按真正看到的局面重新算。same_path 为假时不能把新建议称作在原预案上的反转。executed 始终为 0，控制器不执行这些试验建议。缺窗与停机请看 early_missing、missed 和 stops。

[金球单车包](g18_cpu.zip) 是另一场独立重开的任务，按包内说明解压到单独目录。常规赛和加赛均未实车验证。不要把预警当作现场裁判结果。
"""
def package(dev=False):
    old=OLD/"mini294_stable_lab.zip"
    assert digest(old)==read(OLD/"bundle.json")["sha256"]
    files={}
    with ZipFile(old) as z:
        for k in z.namelist():
            use=k.startswith(("models/watch/","models/endplan/","models/stable294/","models/pulse/"))
            if k.startswith("models/reserve/") and Path(k).name in (
               "back.json","back_greedy.npz","back_late.npz","reserve.onnx","trained.json"):use=True
            if k.startswith("models/") and k.count("/")==1:use=True
            if k.startswith("strategy_v2/") and k.endswith(".py") and (k.count("/")==1 or k.startswith("strategy_v2/portable/")):use=True
            if use or (k.endswith(".py") and not k.startswith("strategy_v2/")):files[k]=z.read(k)
    def add(p):files[p.relative_to(ROOT.parent).as_posix()]=p.read_bytes()
    for k in ("pilot294","pilot294_check","fuse294_live","fuse294_fields","fuse294_policy","anticipate294",
              "stable294_observe","stable294_policy","stable294_live","stable294_routes","stable294_far",
              "stable294_data","stable294_far_data","stable294_routes_data","stable294","whole294_stream"):
        add(ROOT/(k+".py"))
    for k in ("routes/route.onnx","routes/centers.npy","routes/net.json","far/gate.onnx","far/model.json"):add(OLD/k)
    for k in ("model/fused.onnx","model/fused.json"):add(OUT/k)
    if not dev:
        for k in ("plan.json","model.json","model.onnx","examples.npz","shadow.npz","pilot.json"):add(EARLY/k)
    files["g18_cpu.zip"]=(ROOT/"results/g18/g18_cpu.zip").read_bytes()
    files["requirements.txt"]=b"numpy\nonnxruntime\n"
    files["README.md"]=INTRO.encode("utf8")
    with TemporaryDirectory(dir=OUT) as tmp:
        dest=Path(tmp)/"lab"
        def assemble(path):
            files["SHA256SUMS"]=checksums({k:v for k,v in files.items() if k!="SHA256SUMS"})
            with ZipFile(path,"x",ZIP_DEFLATED,compresslevel=3) as z:
                for k,v in sorted(files.items()):z.writestr(k,v)
            with ZipFile(path) as z:
                assert z.testzip() is None
                root=dest/path.stem
                z.extractall(root)
            for k in files:
                if k!="SHA256SUMS":assert (root/k).read_bytes()==files[k]
            return root
        def invoke(src,team,probe=False):
            program="""import os,sys,runpy,json
from pathlib import Path
sys.modules.update({k:None for k in ('torch','warp','scipy','sklearn','cv2','mujoco','mujoco_warp')})
sys.path.insert(0,os.getcwd())
module,team=sys.argv[1:]
used=set()
def audit(event,args):
    if event=='open' and isinstance(args[0],str):
        try:
            k=Path(args[0]).resolve().relative_to(Path.cwd().resolve()).as_posix()
            if k.startswith('models/'):used.add(k)
        except (ValueError,OSError):pass
sys.addaudithook(audit)
sys.argv=['replay']
if team!='bench':sys.argv+=['--team',team,'--sample','--out',team+'.jsonl']
runpy.run_module(module,run_name='__main__')
for n,m in sys.modules.items():
    if getattr(m,'__file__',None) and Path(m.__file__).resolve().is_relative_to(Path.cwd().resolve()) and not m.__file__.startswith('<'):
        used.add(Path(m.__file__).resolve().relative_to(Path.cwd().resolve()).as_posix())
print(json.dumps(sorted(used)))
"""
            module=("fuse294_live" if dev else "pilot294") if not probe else "pilot294_check"
            result=run([sys.executable,"-I","-B","-c",program,"strategy_v2."+module,team],cwd=src,capture_output=True)
            if result.returncode:raise RuntimeError((result.stdout+result.stderr).decode("utf8","replace")[-1600:])
            if not probe:
                d=read(src/(team+".jsonl"))
                assert len(d["windows"])==3 and len(d["route_forecasts"])==161 and not d["missed"]
                assert not d["stops"] and all(not v["executed"] for v in d["windows"])
                if not dev:assert len(d["early"])==3 and all(v["status"]=="ok" for v in d["early"])
            return json.loads(result.stdout.decode().splitlines()[-1])
        warm=assemble(Path(tmp)/"warm.zip")
        keep=set(invoke(warm,"red"))
        if not dev:keep.update(invoke(warm,"bench",True))
        # ONNX Runtime can open weights outside Python's audit hook. Preserve needed .onnx files by name.
        keep.update("strategy_v2/"+x+".py" for x in ("pilot294","pilot294_check","fuse294_live"))
        keep.update("models/"+k for k in ("psro_br_2.onnx","ppo_generalist.onnx","opponent.onnx","adapt.onnx",
                     "gain.onnx","flow.onnx","watch/gru.onnx","stable294/history.onnx","reserve/reserve.onnx",
                     "pulse/pulse.onnx","endplan/first.onnx","endplan/second.onnx"))
        for k in list(files):
            if (k.startswith("models/") or k.endswith(".py")) and k not in keep:del files[k]
        archive=Path(tmp)/NAME
        ready=assemble(archive)
        for team in ("red","white"):invoke(ready,team)
        if not dev:invoke(ready,"bench",True)
        report=dict(count=len(files),size=archive.stat().st_size,sha256=digest(archive),
                      teams=["red","white"],base=digest(old))
        print(report)
        if not dev:
            if (OUT/NAME).exists():raise FileExistsError(NAME)
            archive.replace(OUT/NAME)
            (OUT/"pilot_bundle.json").write_text(json.dumps(report,indent=2),"utf8")
if __name__=="__main__":package("--dry" in sys.argv)
