"""Pure NumPy diagnostic package and isolated checks."""
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from pathlib import Path
import platform
import sys
import subprocess
import numpy as np
from strategy_v2.g9_live import FourFace,STEPS
from strategy_v2.g9_report import verify,evaluate
from strategy_v2.g9_data import ROOT,OUT,checked,digest,read,save,FT,plate_bits


def main():
    _,d=verify()
    model=FourFace()
    fixtures=[]
    bits=plate_bits(d["measured"])
    action,_,_=evaluate(d,bits)
    for side in (0,1):
        live=d["keep"]&d["active"][:,0,5]&(d["side"]==side)
        categories=[(action==2),(action==0)&d["labels"][:,0,2,3],d["labels"][:,0,2,2]&~d["labels"][:,0,2,3]]
        for mask in categories:
            idx=np.flatnonzero(live&mask)
            if not len(idx):
                continue
            i=idx[0]
            trial=dict(board=int(d["board"][i]),side=side,events=[])
            for j,t in enumerate(STEPS[:6]):
                k=FT+4*j
                args=dict(t=t,frames=d["frames"][i,j:j+3].tolist(),state=d["state"][i,min(j,1)].tolist(),
                          side=side,commands=d["cmd"][i,k-4:k].tolist(),pads=bits[i,k-3:k+1].tolist())
                trial["events"].append(dict(args=args,expected=model.estimate(**args)))
            fixtures.append(trial)
    checked({a["events"][0]["expected"]["advice"] for a in fixtures}=={"race","ppo"},"Need different decisions")
    save(OUT/"fixture.json",fixtures)
    paths=[ROOT/(s+".py") for s in ("g5_option","g7_options","g8_inputs","g8_live","g9_inputs","g9_live","g9_watch")]
    paths.extend(OUT/s for s in ("early.npz","late.npz","response_0.npz","response_1.npz","diagnostic.npz","warning.json","fixture.json"))
    files={p.relative_to(ROOT.parent).as_posix():p for p in paths}
    files["check.py"]=ROOT/"g9_check.py"
    contents={s:p.read_bytes() for s,p in files.items()}
    contents["strategy_v2/__init__.py"]=b""
    contents["README.md"]=("""# G9 金球四面触板只读观察器

独立空目录中解压并运行 `python -I check.py`。需 Python 3.10+ 和 NumPy。内有训练棋阵的合成传感器输入与预期值。勿覆盖工程的 __init__.py。本包不含相机、原 PPO、串口读取、触板标定和电机控制。

```python
from strategy_v2.g9_live import FourFace
model = FourFace()
info = model.estimate(t, frames, state, side, commands, pads)
```

- t 是金球阶段从 0 开始的 150 毫秒控制序号，仅 20、24、28、32、36、40 可用。
- frames 是 t−8、t−4、t 时刻的 3×40 本地观测。字段见 g8_inputs.FIELDS，位置与距离单位为毫米。
- state 是技能 0、2、10 的 ETA（不可用填 10000），执行技能、PPO 请求技能、切换标记，共 6 维。在 t=20 或 24 更新，之后保留 24 时的信息。
- side 是红 0 或白 1。commands 为 t−4 至 t−1 四次本车速度命令，场地坐标米每秒。
- pads 为 4×4 布尔数组。行是 t−3..t 的已延迟读数，等价于 t−4..t−1 的物理采样，列按场地 +X、+Y、−X、−Y。需要有效性与超时门，缺失不能补零。
- estimates 的 same_but_slow 指同一己棋前后两次接触且未向己端推进至少 60 毫米。阈值 0.11 为仿真训练折外 F1 优选值。警告误报较多，只作复核。advice 是候选，3 秒先判断，未接管才考虑 3.6 秒。任何时刻都不得从建议直接推导电机速度。

在原工程可挂接已构建的 PhaseLivePolicy。按原规则 reset 并在首球到达时由裁判接口停止。
```python
from strategy_v2.g9_watch import install
watch = install(policy, yaw_quarters=0)
# 每 150 毫秒调用一次，now_ns 与 reader 都使用 CLOCK_BOOTTIME
result = watch.command(observation, own_xy=own_xy, elapsed_s=elapsed_s,
                       touch=reader.snapshot(now_ns), now_ns=now_ns)
record = watch.last if watch.error is None else None
```

yaw_quarters 是安装朝向相对场地 +X 的逆时针 90° 倍数，整场固定。reader.snapshot 按前、左、后、右顺序。观察器从上次或当前包中选择最接近 150 毫秒且年龄 100 至 180 毫秒的有效包。传感器失效后等待完整四次有效历史。观察器保持原控制输出，诊断值仅用于记录。模型仅在 M294 近似仿真上验证，尚无实车标定。
""").encode("utf8")
    archive=OUT/"g9_cpu.zip"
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
    for tick in (20,24,28):
        args=fixtures[0]["events"][(tick-20)//4]["args"]
        values=[]
        for _ in range(320):
            t=perf_counter_ns()
            model.estimate(**args)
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
