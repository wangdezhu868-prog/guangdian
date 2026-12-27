"""Build an isolated lab deployment from verified robot policy assets."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED

from strategy_v2.feint_package import checksums

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"mind"

README="""# 四面推棋 · 对手预测实验包

解压后从包根目录运行。安装 requirements.txt 中的软件。默认 read 保留原战术，额外输出对手预测。
value、gate、cover 为待验证的闭环选项。金球沿用通用 PPO。传感器与电机应在车载系统本地运行。

```python
import json
from pathlib import Path
from strategy_v2.mind_live import MindLivePolicy
from strategy_v2.flow_stream import SensorLoop

policy = MindLivePolicy("red", profile="read")
loop = SensorLoop(policy)
packet = json.loads(Path("vision_net/sample_plan_input.json").read_text("utf8"))
loop.pose(0., (365.,1000.))
loop.radar(0., (2180.,860.))
loop.camera(0., packet)
command = loop.tick(0.)
print(command["natural_direction"], command["zone_alert"], command["change_3s"], command["revise_to"])
```

- 时间为本局秒数，场地坐标为毫米。启动前预热，正式发车前 loop.reset()。每 150 ms 调用 tick，命令超时必须由底盘看门狗刹停。此示例只输出数据。
- natural_zone 预测不新增攻势时对手的占位。hold_home 表示起点和目标时刻均在对方自家门前，recover_home 表示回到自家门前，pressure_our_goal 表示在我方门前，其余为 open_play。zone_probs_4_8s 显示六条路线的末端区域分布，只作战术诊断，不把轨迹推测当成真实意图。
- pressure_probs 为三个时刻对手在我方门前的原始概率估计，zone_alert 是照顾罕见区域的提醒。4.8 秒的我方门前提醒在本次留出棋阵中只有四分之一命中。禁止将提醒直接接到紧急回防或制动。
- natural_direction 依次为不发起战术时，1.2、3、4.8 秒的对手指令预测。home 是对手回自家，attack 是对手向我方，up/down 各为场地 y 减小/增加，wait 包括低速。change_3s 是各战术相对基准造成预测类别不同的概率。相同类别内仍可能有轨迹变化。revise_to 仅在本帧重选时出现。未知输入时停车会省略预测字段。
- 多机组使用 strategy_v2.mind_camera.combine。传入 {相机名: (曝光秒, 该相机包)}，各自已按曝光时姿态映射为 field、mm、visible_polygon_mm 的凸多边形。先去畸变，再按棋顶高 17 mm 标定。只接受同一时钟，过旧视角会被丢弃。用 loop.camera(合流包["time_s"], 合流包) 提交。绝不能把丢帧的相机视野当成空场。
- loop.radar 需要对手中心的可靠二维定位，不能传入单个超声距离。金球重新摆棋后 loop.reset(golden=True)，改为 loop.camera(t, packet, opponent_xy)，不使用 tracker。人工急停及裁判停赛必须在车端独立生效。
- 本包不包含真车标定、串口自动送速或安全认证。以下原版说明仅用于对比。
"""

CHECK="""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
for name in ('torch','warp','mujoco','mujoco_warp','win_lab'):
    sys.modules[name]=None
for line in Path('SHA256SUMS').read_text().splitlines():
    h,k=line.split('  ')
    assert h==hashlib.sha256(Path(k).read_bytes()).hexdigest()
exec(Path('README.md').read_text('utf8').split('```python')[1].split('```')[0])
from strategy_v2.mind_camera import combine
import numpy as np
from time import perf_counter
stats=[]
for color in ('red','white'):
    for profile in ('read','gate','value','cover'):
        bot=MindLivePolicy(color,profile=profile)
        clock=SensorLoop(bot)
        for j in range(52):
            t=18.+j*.15
            packet['visible_polygon_mm']=[[0,0],[3000,0],[3000,2000],[0,2000]]
            data=combine({'F':(t,packet),'L':(t,packet)})
            assert len(data['pieces'])==len(packet['pieces'])
            clock.pose(t,(980.,980.))
            clock.radar(t,(2450.-15*j,900.+j*4))
            clock.camera(t,data)
            start=perf_counter()
            r=clock.tick(t)
            if j>=8:
                stats.append((perf_counter()-start)*1000.)
            assert r['action']!='stop' and len(r['natural_direction'])==3 and len(r['change_3s'])==5
            assert len(r['natural_zone'])==3 and len(r['zone_probs_4_8s'])==6
            assert len(r['zone_alert'])==3 and all(0<=p<=1 for p in r['pressure_probs'])
            assert r['zone_alert']==[bot.goal_names[i] for i in (bot.zone[0,0]*bot.alert_weights).argmax(1)]
            assert 0<=r['intent_id']<=9 and r['profile']==profile
        assert clock.tick(t+.8)['action']=='stop'
        clock.reset(golden=True)
        assert not bot.hist.any() and not bot.memory.any()
        clock.pose(0.,(450.,710.))
        clock.camera(0.,packet)
        assert clock.tick(0.)['phase']=='golden'
        assert clock.tick(60.)['action']=='stop'
print(json.dumps(dict(n=len(stats),tick_ms=np.percentile(stats,[50,95,99,100]).round(3).tolist())))
"""


def package():
    with ZipFile(ROOT/"results"/"feint"/"feint_lab.zip") as z:
        files={k:z.read(k) for k in z.namelist()}
    original=files.pop("SHA256SUMS")
    if original!=checksums(files):
        raise ValueError("Invalid base package")
    for stem in ("mind_features","mind_live","mind_camera","mind_plan"):
        files["strategy_v2/"+stem+".py"]=(ROOT/(stem+".py")).read_bytes()
    info=json.loads((OUT/"model"/"fit.json").read_text("utf8"))
    weights=(OUT/"model"/"opponent.onnx").read_bytes()
    assert sha256(weights).hexdigest()==info["sha256"]["opponent.onnx"]
    assert sha256(files["strategy_v2/mind_features.py"]).hexdigest()==info["sha256"]["mind_features.py"]
    files["models/opponent.onnx"]=weights
    target=json.loads((OUT/"intent"/"fit.json").read_text("utf8"))
    files["models/goal.onnx"]=(OUT/"intent"/"goal.onnx").read_bytes()
    assert sha256(files["models/goal.onnx"]).hexdigest()==target["sha256"]
    assert target["forecast_model"]==info["sha256"]["opponent.onnx"]
    files["models/balance.json"]=(OUT/"intent"/"balance.json").read_bytes()
    files["README.md"]=README.encode("utf8")+b"\n"+files["README.md"]
    files["SHA256SUMS"]=checksums(files)
    with TemporaryDirectory(dir=OUT) as d:
        temp=Path(d)
        with ZipFile(temp/"kit.zip","x",ZIP_DEFLATED) as z:
            for name,body in files.items():
                z.writestr(name,body)
        with ZipFile(temp/"kit.zip") as z:
            z.extractall(temp/"check")
        proc=subprocess.run([sys.executable,"-I","-c",CHECK],cwd=temp/"check",capture_output=True,text=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        stats=json.loads(proc.stdout.splitlines()[-1])
        stats["zip_sha256"]=sha256((temp/"kit.zip").read_bytes()).hexdigest()
        (temp/"kit.zip").replace(OUT/"mind_lab.zip")
        (OUT/"kit_check.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
        print(stats)


if __name__=="__main__":
    package()
