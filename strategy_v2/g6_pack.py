"""Deterministic pure NumPy package with held-out local telemetry and inference timing."""
import platform
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import numpy as np
from strategy_v2.g6_data import ROOT,OUT,load,save,read,digest,checked
from strategy_v2.g6_live import PATH,GoldTimeline,inference
from strategy_v2.g6_route import recommendation


def package():
    checked(digest(PATH)==read(OUT/"fit.json")["hashes"]["gru.npz"],"Model changed")
    d=load("test")
    watch=GoldTimeline()
    choose,_=recommendation(d["x"][:,0],watch.weights)
    pair=[np.flatnonzero((choose==value)&d["live"][:,3])[0] for value in [True,False]]
    x=d["x"][pair]
    save(OUT/"fixture.json",dict(boards=d["board"][pair].tolist(),frames=x.tolist(),
          expected=inference(x,watch.weights).tolist()))
    folder=OUT.relative_to(ROOT.parent)
    files={"check.py":ROOT/"g6_check.py",**{"strategy_v2/"+s:ROOT/s for s in ("g6_live.py","g6_route.py","g5_option.py")},
           **{(folder/name).as_posix():OUT/name for name in ("gru.npz","fixture.json")}}
    body={k:v.read_bytes() for k,v in files.items()}
    body["strategy_v2/__init__.py"]=b""
    body["README.md"]=("""# 金球观察模块 G6

解压到单独目录，仅安装 NumPy 即可执行 `python -I check.py`。包内给出两条仿真留出轨迹和固定数值。
不含整车 PPO、视觉、通信与运动控制。请勿将空的 __init__.py 覆盖旧工程。

```python
from strategy_v2.g6_live import GoldTimeline
from strategy_v2.g5_option import FEATURES, observe
watch = GoldTimeline()
# frames 为按时间排序的 20 维本地观测列表。必须从第一个时刻开始连续收集。
result = watch.predict(frames)
```

只在原 PPO 仍在金球阶段、未分出首球时采样 3.90、5.10、6.00、7.95 秒。
用 observe 从我车、相机跟踪、技能状态和 0.6 秒前的位置计算 FEATURES。距离单位毫米，速度为毫米每秒。
如接入项目已有 PhaseLivePolicy，可显式调用 g6_live.install(policy)，再逐帧调用 policy.command。
watch.last 为最近一次诊断，watch.error 非空时丢弃，回合结束停止使用。
下一帧预测包含已先得分和不可见等情况，不能据此宣称知道对手意图。
g6_route.install_bench 仅供离线复验，可能降低胜率。禁止把诊断自动转为控制。
""").encode("utf8")
    output=OUT/"g6_cpu.zip"
    if not output.exists():
        with ZipFile(output,"w") as z:
            for key,val in sorted(body.items()):
                z.writestr(ZipInfo(key),val,compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as temp,ZipFile(output) as z:
        checked({name:z.read(name) for name in z.namelist()}==body,"Archive content")
        z.extractall(temp)
        test=subprocess.run([sys.executable,"-I","check.py"],capture_output=True,cwd=temp,text=True)
        checked(test.returncode==0,test.stderr)
    timing={}
    for j in range(4):
        data=x[0,:j+1]
        for i in range(20):
            watch.predict(data)
        times=[]
        for i in range(300):
            t=perf_counter_ns()
            watch.predict(data)
            times.append((perf_counter_ns()-t)/1.e6)
        timing[str(j+1)]=np.percentile(times,[50,95,99]).round(4).tolist()
    report=dict(host=platform.processor(),python=platform.python_version(),numpy=np.__version__,
        isolated=test.stdout.splitlines()[0],iterations=300,median_p95_p99_ms=timing,bytes=output.stat().st_size,
        sha256=digest(output),files={s:digest(v) for s,v in files.items()})
    if not (OUT/"package.json").exists():
        save(OUT/"package.json",report)
    checked(read(OUT/"package.json")["sha256"]==digest(output),"Archive hash")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    package()
