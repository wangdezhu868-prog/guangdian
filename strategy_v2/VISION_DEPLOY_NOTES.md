# 赛题一 V2 车载策略联调

## 先验证接口

解压策略包后在解压目录执行下列命令。建议使用 Python 3.12，选择适合板端架构的 NumPy 和 ONNX Runtime。项目虚拟环境已经安装了这两个库。

```powershell
python -m pip install -r requirements.txt
python -m strategy_v2.portable_runtime --model models/ppo_generalist.onnx
python -m strategy_v2.portable_runtime --model models/psro_br_2.onnx
python -m strategy_v2.portable_runtime --model bpr_bundle.json
```

三条命令读取随包的 32 棋样例，输出单步决策，不会连接电机。还有规则模式 `v2_hysteresis`。包内有四个策略 ONNX、相对路径的组合清单和 SHA256SUMS。原项目中直接运行时，将 PPO 文件路径换为 `strategy_v2/results/ppo_generalist/policy_best.onnx`，BR2 换为 `strategy_v2/results/psro_league/br_round_2/policy_best.onnx`，组合清单用 `strategy_v2/results/psro_league/bpr_bundle.json`。

包内只包含从视觉坐标到速度指令的策略。相机采集、YOLO 检测、对车检测、定位、坐标变换、航向闭环和电机驱动由车端接入。桌面大批量仿真与训练走 CUDA。便携端用 NumPy 与 ONNX Runtime 的 CPU 后端。没有实测板端时延。

## 新版保分对照

新包在原四个 ONNX 外附带一份实验金球权重 `models/ppo_gold.onnx`。构造实例时只选一行，每次整场对抗使用同一实例。

```python
from strategy_v2.portable_runtime import PhaseLivePolicy
car = PhaseLivePolicy("red")  # 基线，常规 BR2，金球通用 PPO
# car = PhaseLivePolicy("red", bank_threshold=4, bank_after_s=20.)  # 延后守门
# car = PhaseLivePolicy("red", bank_threshold=8)  # 早期守门，仅复现实验
# car = PhaseLivePolicy("red", golden_model="models/ppo_gold.onnx")  # 仅对照短训练版
```

延后守门从 20 秒起才检查。进入己门附近，车心到己方短墙小于 480 mm，距场地水平中线不超过 260 mm，记忆估算己门至少 4 分且估计领先时，输出 `action="hold_goal"`、`hold_since_s` 和零平移速度。下位机应执行零速度，继续接收停车和复位信号。这个动作不向对车施力，也不主动追车或维持对抗位置。估计可能出错，停住后不会因估计分数改变而自动恢复。它在终场或裁判复位前保持等待，金球阶段关闭。车端若需处理裁判确认的双车卡死，请把裁判的复位纳入现场流程。不要将模拟接触风险计数当作合规判定。

早期守门在物理扰动下失分明显。默认不启用任何固定等待策略。切换模型或开始新一轮实车对照需重新建立实例。对比时保持其他传感器、轮速和对手配置一致。

## 分阶段调用

同时具备独立雷达跟踪与相机对车检测时，可联调分阶段方案。常规赛用 BR2 与雷达对车输入，裁判确认开始金球后改用 PPO 与相机对车输入。两种模型预先载入，每阶段只运行一个。默认路径适用于原项目的随附解压包。传入两种来源时，当前策略只读取对应的一种。下例的坐标仅用于验证调用方式。

```python
import json
from pathlib import Path
from strategy_v2.portable_runtime import PhaseLivePolicy

car = PhaseLivePolicy("red")
obs = json.loads(Path("vision_net/sample_plan_input.json").read_text("utf8"))
result = car.command(obs, own_xy=(200, 1800), elapsed_s=0.,
                     tracker_opponent_xy=(2800, 200), tracker_opponent_vxy=(0, 0))
# 仅在裁判确认重新布棋、开始金球时调用。实车换为新一局真实采集的图像。
car.reset(golden=True)
result = car.command(obs, own_xy=(200, 1800), elapsed_s=0., camera_opponent_xy=None)
print(result["phase"], result["opponent_source"], result["action"])
```

若在原工程根目录调用，构造时传入 `regular_model="strategy_v2/results/psro_league/br_round_2/policy_best.onnx"` 与 `golden_model="strategy_v2/results/ppo_generalist/policy_best.onnx"`。未配置相机对车检测时，不要把雷达位置伪装成相机检测。可先单独运行下方固定模型基线。

## 单一策略持久化调用

```python
import json
from pathlib import Path
from strategy_v2.portable_runtime import PortableLivePolicy

# 每车一个实例。使用相机同步的对车坐标时选择 camera。
bot = PortableLivePolicy("red", "models/ppo_generalist.onnx", opponent_source="camera")
bot.reset(golden=False)
obs = json.loads(Path("vision_net/sample_plan_input.json").read_text("utf8"))
obs["time_s"] = 50.0
cmd = bot.command(obs, own_xy=(200, 1800), elapsed_s=0., opponent_xy=None)
print(cmd["action"], cmd["vx_m_s"], cmd["vy_m_s"])
# 下一拍没有新图像。上一张图不会重复计入棋子记忆。
cmd = bot.command(obs, own_xy=(220, 1790), elapsed_s=.15, new_cam=False)
# 金球另行布阵、清空记忆、重置计时。
bot.reset(golden=True)
```

- 场地左上为原点，向右为正 x，向下为正 y。输入 `units="mm"`、`frame="field"`、车心和棋心均为毫米。红方守左门，白方守右门。每枚棋包含 `x,y,team,value`，颜色取 `red/white/unknown`，未知分值可填 0。
- 以 150 ms 为控制周期，高层神经策略每两拍推理一次。不要让相机帧率改变控制周期。`elapsed_s` 为本局严格递增的秒数，`time_s` 为采集时间戳，重复和过期包不算新图。多个相机同一时刻曝光应先合并去重。曝光时的位姿用于把棋心投影到场地。
- 轮询单面相机务必传该帧的凸多边形 `visible_polygon_mm`，顶点沿边界排列，坐标为场地毫米。直接保留 `vision_net/infer.py` 的此字段。若用 `PieceMap.snapshot()`，需另带该次曝光的覆盖范围。空数组表示不做漏检擦除，省略此字段会按四面同时覆盖的仿真视野处理。只在整枚棋落入当前视野且未被对车遮挡时累计漏检，累计两次会移除。记忆置信度衰减时间常数 16 秒，最长保留 22 秒，扰动和车身重叠可提前清除。
- 对车输入独立于棋子识别。相机同步模式在相邻有效观测间估计速度，非曝光拍短时保留，遇到新图未见对车就清空，断流超过 0.45 秒也清空。默认 `opponent_source="tracker"` 用于独立跟踪器，每拍传 `opponent_xy`，可附 `opponent_vxy`，单位 mm/s。看不到对车时传 None。只有棋子检测而完全没有对车观测的情况尚未进行对照赛。
- 输出为场地坐标 m/s，速度上限 0.65 m/s。底盘需按安装方向换轴和转换单位，自行保持航向。常规赛 120 秒、金球 60 秒达到上限后锁存停车。金球提前进球的裁判信号、定位丢失、输入异常或进程失联均须由车端单独触发停车。收不到命令时不要持续执行上一拍速度。

## 上车验收顺序

1. 静止校准四面相机，核对旋转、轴向和门线误差，测量 300 mm 挡板真实宽度。车轮离地验证速度符号，再低速空场跟踪。
2. 复用原项目 `vision_net/xiangqi11n.onnx` 的整帧 14 类 YOLO11n。512×512 每张图只前向一次，后处理仍随候选框数变化。分别记录稀疏与 32 棋密堆的识别召回、红白错色、高分棋误报，以及采集至指令端到端 p50/p95。分开统计每面相机，不把桌面耗时当作板端承诺。
3. 四面分别实测单棋、异色混排、整条带、贴墙和拐角。记录横移速度、制动距离、棋子侧漏率、进门后又滑出率和定位漂移，回填 GPU 仿真。记录实车加速度、航向偏差和遮挡，必要时重新训练。
