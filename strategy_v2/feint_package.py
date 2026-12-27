"""Build a standalone experimental controller from the verified Flow archive."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"results"/"flow"/"flow_active.zip"
OUT = ROOT/"results"/"feint"/"feint_lab.zip"

README = """# 多步战术实验包

这是备选控制器，保留 Flow 原包的 BR2、预测和金球 ONNX。解压到单独的目录，安装 requirements.txt，并在解压根目录运行下方示例。示例只打印速度，不控制电机。read 是便于联调的实验默认值，尚未在真实车辆上验证。

```python
import json
from pathlib import Path
from strategy_v2.feint_live import FeintLivePolicy
from strategy_v2.flow_stream import SensorLoop

car = FeintLivePolicy("red", profile="read")
loop = SensorLoop(car)
packet = json.loads(Path("vision_net/sample_plan_input.json").read_text("utf8"))
loop.pose(0., (360., 990.))
loop.camera(0., packet)
loop.radar(0., (2520., 800.))
command = loop.tick(0.)
print(command)
```

- 常规赛可选 direct、draw、recall、read、press。使用同一车载接口对比直接行动、诱离、诱回及组合打法。敌方模型仅使用本车观测。
- 如要测试九策略池自博弈求出的混合打法，在赛前调用 `from strategy_v2.feint_mixture import new_match`，然后 `name, car = new_match("red")` 和 `loop = SensorLoop(car)`。可传 seed 固定抽签。每场只抽一次，故障恢复和金球阶段不重抽。bank 使用原 PhaseLivePolicy 的守门接口，没有 stage 字段。混合打法和单独的 read 均属于实验选项。
- 每 150 ms 调用 loop.tick(t)。t 是本轮开始后的秒数，所有输入共享同一个时钟。位置用场地坐标 mm，速度输出 vx_m_s 和 vy_m_s 用场地坐标 m/s。麦轮底盘保持航向，上层应接入独立限速、避碰、指令超时刹车和急停。
- 读取 profile、previous_stage、stage、flank、intent、skill 查看每次决策。flank 为 −1 表示朝场地 y 较小的一侧，+1 为较大的一侧，仅在侧翼动作中解释。stage 表示计划阶段，intent 表示本次运动意图，实际执行技能可能因避让、缺少可推棋段或已在推棋而与计划不同。
- 旧预测模型只有六类输入。6 到 8 号运动按侧路探门编码，9 号按回防编码，执行器保留真实动作。预测值有偏差，不能直接解释为佯攻的因果收益。
- 定位、雷达和相机分别在 300、450 和 600 ms 过期时停车。传感器恢复后 SensorLoop 会重置记忆，避免继续旧路线。结束旧轮回调后用 loop.reset(golden=True) 进入全新相机 PPO 金球局，重新从零计时。裁判提前结束时需由上层立即停车。下一场常规局用 loop.reset(golden=False)。

以下是原 Flow 包的感知接线与基线对照说明。联调新战术时保留上面的 FeintLivePolicy 实例，不使用下面示例中的 FlowLivePolicy 初始化。utilities 和 active_look 属于原 Flow 控制器。
"""

CHECK = """
from pathlib import Path
import hashlib, math, sys
sys.path.insert(0, str(Path.cwd()))
for name in ("torch", "warp", "mujoco", "mujoco_warp", "win_lab", "cv2"):
    sys.modules[name] = None
for line in Path("SHA256SUMS").read_text().splitlines():
    digest, f = line.split("  ")
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == digest
exec(Path("README.md").read_text("utf8").split('```python')[1].split('```')[0])
assert command["phase"] == "regulation" and command["profile"] == "read"
from strategy_v2.feint_live import PROFILES
for team in ("red", "white"):
    for profile in PROFILES:
        bot = FeintLivePolicy(team, profile=profile)
        loop = SensorLoop(bot)
        for i in range(32):
            t = 24. + i*.15
            x = 580. + 50.*i
            loop.pose(t, (x if team=="red" else 3000.-x, 1000.))
            loop.radar(t, (2700. if team=="red" else 300., 880.))
            if i % 2 == 0:
                loop.camera(t, packet)
            r = loop.tick(t)
            assert r["profile"] == profile and r["action"] != "stop"
            assert 0 <= r["intent_id"] < 10 and r["stage"]
            assert math.hypot(r["vx_m_s"], r["vy_m_s"]) <= .651
        assert loop.tick(t+.75)["action"] == "stop"
        loop.reset(golden=True)
        assert not bot.state.any() and not bot.hidden.any()
        loop.pose(0., (700., 700.))
        loop.camera(0., packet)
        assert loop.tick(0.)["phase"] == "golden"
        assert loop.tick(60.)["action"] == "stop"
from strategy_v2.feint_mixture import new_match,draw_profile
spec=json.loads(Path("league.json").read_text("utf8"))
sampled=set()
for seed in range(2000):
    name=draw_profile(spec,seed)
    if name in sampled:
        continue
    actual,bot=new_match("red",seed=seed)
    assert name==actual
    sampled.add(name)
    loop=SensorLoop(bot)
    loop.pose(0.,(365.,1000.))
    loop.camera(0.,packet)
    loop.radar(0.,(2420.,1000.))
    assert loop.tick(0.)["phase"]=="regulation"
assert sampled=={n for n,w in zip(spec["arms"],spec["solver"]["mixture"]) if w>0.}
print("Both colors, all tactical profiles, PSRO sampling, loss of input and golden phase passed")
"""


def checksums(files):
    return "".join(f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())).encode()


def package(base=BASE, out=OUT, *, replace=False):
    if out.exists() and not replace:
        raise FileExistsError(f"{out} exists. Pass --replace to rebuild the experiment.")
    if base.resolve() == out.resolve():
        raise ValueError("Keep the original Flow archive")
    with ZipFile(base) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    original = files.pop("SHA256SUMS")
    if checksums(files) != original:
        raise ValueError("Source archive failed SHA256SUMS validation")
    for name in ("feint_live.py", "feint_plan.py", "feint_motion_cpu.py", "feint_mixture.py"):
        files["strategy_v2/"+name] = (ROOT/name).read_bytes()
    files["league.json"] = (ROOT/"results"/"feint"/"league.json").read_bytes()
    spec = json.loads(files["league.json"])
    if sha256(files["strategy_v2/feint_plan.py"]).hexdigest()!=spec["plan_hash"]:
        raise ValueError("Policy code changed since PSRO")
    files["README.md"] = README.encode() + b"\n\n" + files["README.md"]
    files["SHA256SUMS"] = checksums(files)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        path = Path(work)/"release.zip"
        with ZipFile(path, "x", ZIP_DEFLATED) as archive:
            for key, v in files.items():
                archive.writestr(key, v)
        with ZipFile(path) as archive:
            archive.extractall(Path(work)/"isolated")
        subprocess.run([sys.executable, "-I", "-c", CHECK], cwd=Path(work)/"isolated", check=True)
        if replace:
            path.replace(out)
        else:
            with out.open("xb") as dst:
                dst.write(path.read_bytes())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--replace", action="store_true")
    args = p.parse_args()
    print(package(args.base, args.out, replace=args.replace))
