"""Deterministic CPU-only diagnostic bundle, tested in a fresh temporary directory."""
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from pathlib import Path
import platform
import sys
import subprocess
import numpy as np
from strategy_v2.g7_watch import Observer
from strategy_v2.g7_report import check_fit,policy_results
from strategy_v2.g7_data import ROOT,OUT,checked,digest,read,save


def main():
    record,tr=check_fit()
    checked(read(OUT/"intent_fit.json")["hash"]==digest(OUT/"intent.npz"),"Intent hash")
    _,a,_=policy_results(tr)
    w=Observer()
    fixtures=[]
    for i in (0,2,3):
        ids=np.flatnonzero(tr["keep"]&tr["eligible"]&(a==i))
        if not len(ids):
            continue
        x=tr["frames"][ids[0]]
        r=w.model.predict(x)
        s=w.skill.predict(x)
        row=dict(frames=x.tolist(),train_board=int(tr["board"][ids[0]]),choice=r["research_choice"],
                 now=list(s["current_skill"].values()))
        for name in ("escape","relane"):
            row[name]=list(r["by_action"][name]["5.70"]["vs_ppo"].values())
            row["skill_"+name]=list(s["future"][name]["5.70"]["comparison"].values())
        fixtures.append(row)
    save(OUT/"fixture.json",fixtures)
    paths=[ROOT/(s+".py") for s in ("g5_option","g7_options","g7_watch","g7_intent","g7_live")]
    paths.extend(OUT/s for s in ("policy.npz","response.npz","intent.npz","fixture.json"))
    files={p.relative_to(ROOT.parent).as_posix():p for p in paths}
    files["check.py"]=ROOT/"g7_check.py"
    contents={s:p.read_bytes() for s,p in files.items()}
    contents["strategy_v2/__init__.py"]=b""
    contents["README.md"]=("""# G7 金球 5.10 秒只读观察

解压到独立文件夹，用安装了 NumPy 的 Python 执行 `python -I check.py`。请勿覆盖现有项目。
训练样例用于数值校验。仅适用于金球原 PPO 策略，模拟车体 294 毫米，未实车标定。

```python
from strategy_v2.g7_watch import Observer
watch = Observer()
# frames 形状为 (3, 28)，依次是第 3.90、4.50、5.10 秒。
diagnostic = watch.model.predict(frames)
if diagnostic["eligible"]:
    skills = watch.skill.predict(frames)
```

若使用项目内的 PhaseLivePolicy，显式调用 g7_watch.install(policy)，逐帧执行原策略。
Observer.tick 收集第 3.30 秒起的必要位置。输入为毫米和毫米每秒，时钟误差要求小于 75 毫秒。
到第 5.10 秒读取 watch.last，包含对手速度方向概率、技能概率和相对原 PPO 的响应概率。
若 watch.error 非空或本局已结束，丢弃诊断。research_choice 仅供实验，不接管控制。
不得通过这些概率断言对手真实意图。程序不包含相机驱动、原 PPO、串口和电机。
""").encode("utf8")
    archive=OUT/"g7_cpu.zip"
    if not archive.exists():
        with ZipFile(archive,"w") as f:
            for s,v in sorted(contents.items()):
                f.writestr(ZipInfo(s),v,compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as tmp,ZipFile(archive) as z:
        checked({s:z.read(s) for s in z.namelist()}==contents,"Package changed")
        z.extractall(tmp)
        run=subprocess.run([sys.executable,"-I","check.py"],cwd=tmp,capture_output=True,text=True)
        checked(run.returncode==0,run.stderr)
    times=[]
    for _ in range(320):
        t=perf_counter_ns()
        w.model.predict(x)
        w.skill.predict(x)
        times.append((perf_counter_ns()-t)/1.e6)
    stats=dict(isolated=run.stdout.splitlines()[0],host=platform.processor(),python=platform.python_version(),
               bytes=archive.stat().st_size,sha256=digest(archive),files={s:digest(p) for s,p in files.items()},
               observations=300,p50_p95_p99_ms=np.percentile(times[20:],[50,95,99]).round(4).tolist())
    if not (OUT/"package.json").exists():
        save(OUT/"package.json",stats)
    checked(read(OUT/"package.json")["sha256"]==digest(archive),"Hash changed")
    print(stats)


if __name__=="__main__":
    main()
