"""Verify an optional lane controller in the extracted portable lab with no simulator."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"g3"
CHECK="""
import sys,hashlib,json,math
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
for name in ("torch","warp","mujoco","mujoco_warp","win_lab","cv2"):
    sys.modules[name]=None
for line in Path("SHA256SUMS").read_text().splitlines():
    digest,f=line.split("  ")
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
from strategy_v2.portable_runtime import PhaseLivePolicy
from strategy_v2.g3_race import install
from strategy_v2.flow_stream import SensorLoop
for team in ("red","white"):
    sign=1 if team=="red" else -1
    policy=PhaseLivePolicy(team)
    s=install(policy)
    loop=SensorLoop(policy)
    loop.reset(golden=True)
    for round_id in range(2):
        loop.reset(golden=True)
        piece=dict(team=team,x=1500-250*sign,y=1000+150*sign,value=3)
        for i in range(56):
            t=.15*i
            loop.pose(t,(1500.-sign*1300.,1000.+sign*800.))
            packet=dict(units="mm",frame="field",pieces=[piece])
            loop.camera(t,packet)
            res=loop.tick(t)
            assert res["phase"]=="golden" and res["opponent_source"]=="camera"
            assert math.hypot(res["vx_m_s"],res["vy_m_s"])<=.651
            if i==0:
                assert s[0,3]==1 and s[0,0]==1
                assert res["vx_m_s"]*sign>0.0
        assert s[0,0]==4
        assert loop.tick(60.)["action"]=="stop"
print("Portable interfaces, color swap, reset, timeout and lane activation passed")
"""
README="""# 金球侧翼试验

保留原包默认 PPO。要单独试验侧翼方案，初始化控制器后、创建 SensorLoop 前调用以下代码。

```python
from strategy_v2.g3_race import install
state = install(car)
```

令 `car` 为上一层 PhaseLivePolicy 或其子类实例。向 SensorLoop 发送 `reset(golden=True)`，金球每轮第一次控制时自动清空状态，正常时间不触发新路线。仅使用视觉，保留超时停车和裁判提前停车接口。示例中的 60 秒是金球上限，检测到裁判结束信号应立即停车。不要把本实验控制器直接接到未经限速和急停验证的底盘。

本包仍采用原始通用 PPO 权重。单独训练的 G3 和第 2 次更新均属对照候选，未覆盖默认模型。

"""
def package():
    src=ROOT/"results"/"feint"/"feint_lab.zip"
    with ZipFile(src) as z:
        files={n:z.read(n) for n in z.namelist()}
    def checksums():
        return "".join(f"{sha256(v).hexdigest()}  {n}\n" for n,v in sorted(files.items())).encode()
    if files.pop("SHA256SUMS")!=checksums():
        raise ValueError("Parent package checksum differs")
    files["strategy_v2/g3_race.py"]=(ROOT/"g3_race.py").read_bytes()
    files["README.md"]=README.encode()+files["README.md"]
    files["SHA256SUMS"]=checksums()
    OUT.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=OUT) as folder:
        root=Path(folder)
        with ZipFile(root/"candidate.zip","x",ZIP_DEFLATED) as z:
            for name,data in files.items():
                z.writestr(name,data)
        with ZipFile(root/"candidate.zip") as z:
            z.extractall(root/"isolated")
        subprocess.run([sys.executable,"-I","-c",CHECK],cwd=root/"isolated",check=True)
        with (OUT/"lane_lab.zip").open("xb") as f:
            f.write((root/"candidate.zip").read_bytes())


if __name__=="__main__":
    package()
