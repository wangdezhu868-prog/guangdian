"""Portable NumPy package. Build from training examples only."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import subprocess
import platform
import sys
import numpy as np
from strategy_v2.g11_design import ROOT,OUT,save,read,digest,checked
from strategy_v2.g11_policy import Driver,G10
from strategy_v2.g11_data import train,readings
from strategy_v2.g11_report import verify,decisions


def fixtures():
    verify()
    d=train()
    bits=readings(d)
    a=decisions(d,"fused")["action"]
    samples=[]
    driver=Driver()
    for tag in (2,0,3):
        for side in (0,1):
            ids=np.flatnonzero(d["keep"]&(d["side"]==side)&(a==tag)&d["active"][:,1])
            if not len(ids):
                continue
            i=ids[0]
            driver.reset()
            items=[]
            for j,t in enumerate((20,24)):
                if driver.stage!=t:
                    break
                args=dict(t=t,hist=d["hist"][i,j].tolist(),tr=d["tr"][i,j].tolist(),
                    st=d["st"][i,j].tolist(),side=side,field_bits=bits[i,j].tolist())
                out=driver.observe(**args)
                items.append(dict(inputs=args,expected=out))
            checked(out["advice"]=={2:"early",0:"ppo",3:"late"}[tag],"Decision mismatch")
            samples.append(dict(board=int(d["board"][i]),items=items))
    save(OUT/"fixtures.json",samples)
    return samples


def package():
    samples=fixtures()
    files=[ROOT/(n+".py") for n in ("g5_option","g7_options","g8_inputs","g8_live","g9_inputs","g9_live",
            "g10_live","g10_window","g10_lane","g10_inputs","g10_watch","g11_watch","g11_policy")]
    files.extend(G10/s for s in ("window.json","window_vision.npz","window_fused.npz","lane.npz","event.npz"))
    files.extend(OUT/s for s in ("fused_20.npz","fused_24.npz","fixtures.json"))
    contents={p.relative_to(ROOT.parent).as_posix():p.read_bytes() for p in files}
    contents["check.py"]=(ROOT/"g11_check.py").read_bytes()
    contents["strategy_v2/__init__.py"]=b""
    contents["README.md"]=("""# G11 金球只读研究原型

解压至独立空目录后执行 `python -I check.py`。只需 Python 3.10+ 和 NumPy。固定样例来自 G9 开发棋阵。

```python
from strategy_v2.g11_policy import Driver
d = Driver()
for item in case["items"]:  # case 取自 strategy_v2/results/g11/fixtures.json
    print(d.observe(**item["inputs"]))
d.reset()
```

t=20 为开局 3.00 秒，t=24 为 3.60 秒。每局至多建议一次，已建议或终局后停用。hist 为最近五帧 53 维 g10_inputs.encode，tr 是当下 32×6 视觉轨迹。st 是 0、2、10 三技能 ETA（不可用填 10000）、当前技能、PPO 拟选技能和切换位。side 红0白1。field_bits 为延迟约150ms的五帧四位信号，场地 +X、+Y、−X、−Y，任一帧不可靠传 None，回退 PPO。

原工程中可用 w=strategy_v2.g11_watch.install(policy,heading_quarters=0) 包装 PhaseLivePolicy。每 150ms 调用 w.command(observation,touch=reader.snapshot(now_ns),now_ns=now_ns,**kwargs)，CLOCK_BOOTTIME。阅读 w.readings、w.error、w.touch_error。场地 X 右 Y 下，车头由 +X 顺时针量整 90°，无转向。不能重复装钩子。event 按 none、y<1000、y>=1000、both、ended 排列。没有实测标定，不可感知棋色或以触板断言成功。仅影子诊断，未通过盲测胜率准入，禁止按建议自动改写电机。包内不含相机、PPO、控制器或安全逻辑。
""").encode("utf8")
    path=OUT/"g11_cpu.zip"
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
    sample=next(s for s in samples if len(s["items"])==2)
    driver=Driver()
    steps=[[],[]]
    for rep in range(310):
        driver.reset()
        for j,item in enumerate(sample["items"]):
            start=perf_counter_ns()
            driver.observe(**item["inputs"])
            if rep>=10:
                steps[j].append((perf_counter_ns()-start)/1.e6)
    for j,took in enumerate(steps):
        timing[str(20+4*j)]=np.percentile(took,[50,95,99]).round(4).tolist()
    report=dict(host=platform.processor(),python=platform.python_version(),numpy=np.__version__,
             verified=run.stdout.splitlines()[0],bytes=path.stat().st_size,sha256=digest(path),p50_p95_p99_ms=timing,
             observations=len(took),source={p.relative_to(ROOT.parent).as_posix():digest(p) for p in files})
    if not (OUT/"package.json").exists():
        save(OUT/"package.json",report)
    checked(read(OUT/"package.json")["sha256"]==digest(path),"Package")
    print(report["verified"],report["bytes"],timing)


if __name__=="__main__":
    package()
