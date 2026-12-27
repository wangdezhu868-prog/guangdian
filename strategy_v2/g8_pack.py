"""Pure NumPy diagnostic package and isolated checks."""
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from pathlib import Path
import platform
import sys
import subprocess
import numpy as np
from strategy_v2.g8_live import GoldReadout,STEPS
from strategy_v2.g8_report import verify
from strategy_v2.g8_data import ROOT,OUT,checked,digest,read,save


def main():
    rec,tr=verify()
    model=GoldReadout()
    fixtures=[]
    choices=set()
    for i in np.flatnonzero(tr["keep"]&tr["active"][:,0,-1]):
        state=tr["state"][i].tolist()
        frames=tr["frames"][i].tolist()
        r=model.predict(20,frames[:3],state)
        key=(r["advice"],bool(tr["labels"][i,0,0,1]))
        if key in choices:
            continue
        choices.add(key)
        q=[model.predict(t,frames[j:j+3],state if t==20 else None) for j,t in enumerate(STEPS)]
        fixtures.append(dict(frames=frames,state=state,board=int(tr["board"][i]),choice=r["advice"],
             delta=r["estimated_win_difference"],contact=[list(y["contact"].values()) for y in q],
             p=[y["ppo_terminal_win"] for y in q],response=list(r["opponent"]["3.60"]["response"].values())))
        if len(choices)==3:
            break
    checked({q["choice"] for q in fixtures}=={"race","ppo"},"Need both actions")
    save(OUT/"fixture.json",fixtures)
    paths=[ROOT/(s+".py") for s in ("g5_option","g7_options","g8_watch","g8_inputs","g8_live")]
    paths.extend(OUT/s for s in ("gate.npz","rival.npz","touch.npz","fixture.json"))
    files={p.relative_to(ROOT.parent).as_posix():p for p in paths}
    files["check.py"]=ROOT/"g8_check.py"
    contents={s:p.read_bytes() for s,p in files.items()}
    contents["strategy_v2/__init__.py"]=b""
    contents["README.md"]=("""# G8 金球接触诊断与选线观察

解压至独立文件夹，执行 `python -I check.py`。只需 NumPy，附三条训练棋阵的模拟观测样例。请勿将包内空白 __init__.py 覆盖现有项目。

```python
from strategy_v2.g8_live import GoldReadout
model = GoldReadout()
# history 依次为 1.80、2.40、3.00 秒的三帧各 40 维本地观测。
# state 为技能 0、2、10 的 ETA（不可用取 10000），当前执行技能、PPO 请求技能、切换标记。
forecast = model.predict(20, history, state)
# 3.60 秒及以后只用最近 3 个采样点
next_forecast = model.predict(24, next_history)
```

40 维观测见 g8_inputs.FIELDS，来自本车相机跟踪、位置和技能信息，坐标单位毫米。
本工程中可直接在相机版金球 PPO 的 PhaseLivePolicy 上调用 `from strategy_v2.g8_watch import install`、`observer = install(policy)`。
保持原 policy.command 每 150 毫秒一次。金球从 1.20 秒起保留位置。读取 observer.readings[tick]，时点 20、24、28、32、36、40、44。
observer.error 非空或比赛已结束时丢弃预测。仅 3.00 秒给出一次研究建议，其余时刻估计接触、同一枚棋子推进以及原 PPO 终局胜率。
接触概率是模拟器统计估计，不能代替力传感器。控制动作不会改变。未实车校准。包内不含相机采集、原控制器或电机接口。
""").encode("utf8")
    archive=OUT/"g8_cpu.zip"
    if not archive.exists():
        with ZipFile(archive,"w") as f:
            for name,item in sorted(contents.items()):
                f.writestr(ZipInfo(name),item,compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as tmp,ZipFile(archive) as z:
        checked({s:z.read(s) for s in z.namelist()}==contents,"Package changed")
        z.extractall(tmp)
        run=subprocess.run([sys.executable,"-I","check.py"],cwd=tmp,capture_output=True,text=True)
        checked(run.returncode==0,run.stderr)
    times={}
    for tick,frames,st in ((20,fixtures[0]["frames"][:3],fixtures[0]["state"]),(36,fixtures[0]["frames"][4:7],None)):
        values=[]
        for _ in range(320):
            t=perf_counter_ns()
            model.predict(tick,frames,st)
            values.append((perf_counter_ns()-t)/1.e6)
        times[str(tick)]=np.percentile(values[20:],[50,95,99]).round(4).tolist()
    stats=dict(isolated=run.stdout.splitlines()[0],host=platform.processor(),python=platform.python_version(),
               bytes=archive.stat().st_size,sha256=digest(archive),files={s:digest(p) for s,p in files.items()},
               observations=300,p50_p95_p99_ms=times)
    if not (OUT/"package.json").exists():
        save(OUT/"package.json",stats)
    checked(read(OUT/"package.json")["sha256"]==digest(archive),"Package hash")
    print(stats["isolated"],stats["bytes"],times)


if __name__=="__main__":
    main()
