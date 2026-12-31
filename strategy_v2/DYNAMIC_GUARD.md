# 动态守门联调

解压到独立目录，从解压根目录启动，安装 requirements.txt。下面的代码显式开启实验策略。用 `DynamicLivePolicy("red")` 可回到 20 秒后满足 4 分和估计领先条件时原地守门的对照组。白方传 `"white"`。

```python
import json
from pathlib import Path
from strategy_v2.exit_live import DynamicLivePolicy

weights = json.loads(Path("models/guard.json").read_text("utf8"))
selected = json.loads(Path("guard_selection.json").read_text("utf8"))["gate"]
car = DynamicLivePolicy("red", gate=selected, weights=weights)
car.reset(golden=False)
packet = json.loads(Path("vision_net/sample_plan_input.json").read_text("utf8"))
cmd = car.command(packet, own_xy=(380., 1000.), elapsed_s=0.,
                  tracker_opponent_xy=(2600., 800.), tracker_opponent_vxy=(-120., 0.))
print(cmd)
```

如果包内同时包含 `models/trailing.json` 和 `trailing_selection.json`，将上例中的两个文件名同时改为这两个文件，可测试根据落后估计出击的实验模型。两种模型的训练目标不同，请勿混用配置和参数。

示例坐标仅用于检查接口。实车每 150 ms 输入一次本车定位、雷达对车位置及速度，单位为 mm 和 mm/s。新相机帧到达时传识别包，缺帧时传 `new_cam=False`。坐标必须已转换到场地系。对车轨迹过期不会触发新出击。根据比赛时钟判断各窗口，只取该时刻起 150 ms 内的首个控制包。缺包跳过，不能用历史帧补出击。

守门时 `action="hold_goal"`。首次出击后返回 `raid_since_s`，本轮不再切回守门，正常执行避让。金球必须重新摆棋并调用 `car.reset(golden=True)`，对车输入改用 `camera_opponent_xy`。金球仍用原始 PPO。裁判停赛、通信超时、底盘限速、实车避碰和急停由外层控制器执行。仿真中的接触标记只供筛查。没有实车验证前，不要把示例速度直接下发电机。
