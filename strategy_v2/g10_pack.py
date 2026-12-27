"""Portable NumPy package. Build from training examples only."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import subprocess
import platform
import sys
import numpy as np
from strategy_v2.g10_data import ROOT,OUT,SEEDS,load,plate_bits,save,read,digest,checked,SLOTS
from strategy_v2.g10_watch import Hybrid,TIMES
from strategy_v2.g10_inputs import BENCH


def fixtures():
    tr=load("train")
    pads=plate_bits(tr["force"])[:,SLOTS]
    frames=[]
    for tag in SEEDS:
        if tag.startswith("train"):
            with np.load(ROOT/"results"/"g9"/(tag+".npz")) as z:
                frames.append(z["tracks"][0][:,SLOTS])
    frames=np.concatenate(frames)
    samples=[]
    observer=Hybrid(with_lane=True)
    for index,(side,domain,col) in enumerate(((0,0,4),(1,0,2),(0,1,2),(1,1,4))):
        valid=(tr["side"]==side)&(tr["domain"]==domain)&tr["active"][:,-1]&tr["binary"][:,7:,col].any(1)
        i=np.flatnonzero(valid)[0]
        record=dict(board=int(tr["board"][i]),side=side,items=[])
        observer.reset()
        for j,t in enumerate(TIMES):
            bits=None if (index==2 and t==23) or index==3 else pads[i,j].tolist()
            x=tr["x"][i,j].tolist()
            cam=frames[i,j].tolist()
            out=observer.step(t,x,side,bits,cam)
            record["items"].append(dict(visual=x,bits=bits,tracks=cam,expected=out if t in BENCH else None))
        samples.append(record)
    save(OUT/"fixtures.json",samples)
    return samples


def package():
    samples=fixtures()
    files=[ROOT/(n+".py") for n in ("g5_option","g7_options","g8_inputs","g8_live","g9_inputs","g9_live",
                           "g10_live","g10_window","g10_lane","g10_inputs","g10_watch")]
    files.extend(OUT/s for s in ("limits.json","window.json","vision.npz","fused.npz","window_vision.npz",
                       "window_fused.npz","lane.npz","event.npz","fixtures.json"))
    contents={p.relative_to(ROOT.parent).as_posix():p.read_bytes() for p in files}
    contents["check.py"]=(ROOT/"g10_check.py").read_bytes()
    contents["strategy_v2/__init__.py"]=b""
    contents["README.md"]=("""# G10 金球只读观察器

请解压到独立空目录，再执行 `python -I check.py`。需要 Python 3.10+ 和 NumPy。四条训练样例覆盖两色、两物理域、正常读板、单帧掉线和无触板。本包没有相机驱动、硬件标定、底盘控制和原始 PPO。

```python
from strategy_v2.g10_watch import Hybrid
watch = Hybrid(with_lane=True)
# 从金球 t=13 连续输入到 t=40，每步 150 毫秒，两局之间调用 watch.reset()
result = watch.step(t, visual, side, field_bits, tracks)
```

visual 为 g10_inputs.encode 导出的 53 维相机与里程观测。previous 和 current 由 g8_inputs.vision 计算，cmd 是上一周期发出的场地速度，单位 m/s。tracks 是时刻 t 已可用的 32×6 轨迹，依次为 x_mm、y_mm、队别、分值、龄秒、置信度。己方 side 红 0 白 1。field_bits 是上一物理周期的四位有效信号，按场地 +X、+Y、−X、−Y 排列，失效传 None。场地 X 向右 Y 向下。heading_quarters=0 时对应前、右、后、左。

触板无效时窗口模型自动使用视觉，四次历史之后再加一次当前有效信号即可恢复。任一缺失后 GRU 沿用独立运行的纯视觉分支直到本局重置。t=20 前返回 None，之后可每步观察，正式复核时点为 20、24、28、32、36、40。实验性半区预测只在这六个时点验证。experimental.p_y_ge_1000_given_single_half 以接下来 600 毫秒确有单半区新碰棋为条件。需同时查看 experimental.event 的 none、both 和 ended。

原工程对 PhaseLivePolicy 使用 strategy_v2.g10_watch.install(policy, heading_quarters=0, with_lane=True)，每 150 毫秒以 watch.command 代替原调用，增加 touch=reader.snapshot(now_ns) 和 now_ns=now_ns，时基 CLOCK_BOOTTIME。不要同时装多个钩子。读取 watch.last、watch.error、watch.touch_error；输出为研究估计，只读，不自动接管。首球停机与保护逻辑由原控制系统负责。
""").encode("utf8")
    path=OUT/"g10_cpu.zip"
    if not path.exists():
        with ZipFile(path,"w") as z:
            for name,v in sorted(contents.items()):
                z.writestr(ZipInfo(name),v,compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as root,ZipFile(path) as z:
        checked({k:z.read(k) for k in z.namelist()}==contents,"Changed package")
        z.extractall(root)
        run=subprocess.run([sys.executable,"-I","check.py"],cwd=root,capture_output=True,text=True)
        checked(run.returncode==0,run.stderr)
    timing={}
    sample=samples[0]
    for extra in (False,True):
        watch=Hybrid(with_lane=extra)
        took=[]
        for rep in range(16):
            watch.reset()
            for t,v in zip(TIMES,sample["items"]):
                start=perf_counter_ns()
                watch.step(t,v["visual"],sample["side"],v["bits"],v["tracks"])
                if rep>0 and t>=20:
                    took.append((perf_counter_ns()-start)/1.e6)
        timing["with_lane" if extra else "basic"]=np.percentile(took,[50,95,99]).round(4).tolist()
    report=dict(host=platform.processor(),python=platform.python_version(),numpy=np.__version__,
             verified=run.stdout.splitlines()[0],bytes=path.stat().st_size,sha256=digest(path),p50_p95_p99_ms=timing,
             observations=len(took),source={p.relative_to(ROOT.parent).as_posix():digest(p) for p in files})
    if not (OUT/"package.json").exists():
        save(OUT/"package.json",report)
    checked(read(OUT/"package.json")["sha256"]==digest(path),"Package")
    print(report["verified"],report["bytes"],timing)


if __name__=="__main__":
    package()
