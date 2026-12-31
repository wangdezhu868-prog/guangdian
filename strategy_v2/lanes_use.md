# Mini 294 · 车端只读联调

[七分支逐拍复盘](results/lanes/review.html)　·　[金球 G8 复盘](results/g8/review.html)　·　[金球接触实验](results/g8/金球G8接触与选线.md)　·　[假对手制作](../hardware_v3/dummy/README.md)　·　[刹停与日志](../hardware_v3/stop/README.md)

本包供台架和离线回放使用。默认继续原 read 加 PPO 金球，只记录新模型判断。软件没有接管真实底盘。实测轮距、载重、测距视场、最小间隙和停距均未确定。桌面 Windows 上的模拟时钟验收可直接运行。Pi 相机采集使用 Linux BOOTTIME，硬件单独标定。

## 解压后先检查

在压缩包解开的顶层运行。保留 models、strategy_v2、hardware_v3、rival_vision 的相对位置。旧版文档中指向研究工程的 GPU 训练命令不属于此联调包。请将 [G8 独立包](results/g8/g8_cpu.zip) 解压到另外一个空目录，按[复验方法](results/g8/复验方法.md)运行，防止目录重名。

```powershell
python -m pip install -r requirements.txt
python -m strategy_v2.lanes_verify
python -m strategy_v2.watch_verify
python -m rival_vision.verify
python -m hardware_v3.verify_stack
python -m hardware_v3.stop.dryrun --out stop_synthetic.json
```

[模型端侧检查记录](results/lanes/cpu.json)包括红白各 800 个常规和 46 个金球控制拍。比较只读模式和旧控制器的动作，另外覆盖新模式的模拟输入、过期重置与异形输入。离线包没有实体串口下发流程。

## 用合成传感器读出预测

```python
from strategy_v2.lanes_live import LanePolicy
from strategy_v2.flow_stream import SensorLoop

p = LanePolicy("red", lane_mode="observe", effect="models/effect")
loop = SensorLoop(p)
for i in range(800):
    t = i * .15
    loop.pose(t, (390., 995.))
    loop.camera(t, {"units":"mm","frame":"field","pieces":[]})
    loop.radar(t, (2200., 1030.), (0., 0.))
    row = loop.tick(t + .04)
    if "if_read" in row and i % 80 == 0:
        print(t, row["if_read"])
print(p.profiles, p.route_log, p.forecast_mm())
```

- 传感器统一使用场地毫米坐标，X 向右，Y 向下。输入时刻和决策时刻共用同一局起点。车姿、车载相机、对手跟踪的过期门槛各为 0.30、0.60、0.45 秒。不要把失去的棋子或对手填成零坐标。赛段切换先运行 `loop.reset(golden=True)`，新常规局运行 `loop.reset()`。
- 开始至第 102 秒，每 600 ms 用 58 个本地特征更新一次。每次输出 `if_read.read_mm` 及 `near_probability`。前者表示维持原策略时对手在 0.6、1.2 和 3 秒后的估计中心，后者指接下来五个采样点至少一次两车在两条轴上都相距不足 450 mm 的概率。这是接近提示，不能当作实车急停或撞车判定。
- `profiles` 是与训练库十种已知风格的相似程度，库外对手也会给出库内分布。第 102 秒的 `reports[0]` 包含三种选择的 12 条路径、方向概率和相对变向率。内部 `lane_centers` 使用己方门为 x 原点、y 为场地中线偏移的米坐标。用 `forecast_mm()` 读实际第一动作对应的加权位置，自动转回原场地毫米。观察模式对应继续 read。第 103.2 秒修正仅记入 `route_log`，不覆盖起始预测。
- `lane_mode` 可选 `observe`、`replan`、`window`、`guided`。后三项是软件实验模式。window 叠加速度采样，guided 再加预判选侧。没有完整的 171 帧历史时，不执行模型离门和预测选边。近距速度模块只依赖当前跟踪，在两个实验模式下仍可运行。起始模型失效时保留旧两步决策且不修正选边。发现时间错误、长时间丢帧或跟踪失效时，优先检查 SensorLoop 返回的 stop。

## 接入台架的时间戳

在现有采集进程里，传感器回调把原始 BOOTTIME 纳秒减去本局起点再换为秒。只在控制线程中使用下面的封装，一次调用会执行一次 tick，同一拍不要再调用第二遍。它只记录预测，不会把命令写入串口。配套日志还需要独立记录相机、试验时间段等信息，见[台架说明](../hardware_v3/stop/README.md)。

```python
from strategy_v2.lanes_log import recorded_tick

def on_control_tick(loop, active_recorder, round_start_boottime_ns):
    return recorded_tick(loop, active_recorder, epoch_ns=round_start_boottime_ns)
```

首次做静态手推试验时，应直接使用 [D06 测量流程](../hardware_v3/dummy/MEASURE.md)和 [hand.py](../hardware_v3/stop/hand.py)。该采集只测现有相机与跟踪，缺少整场棋局所需的其他输入。不能将静态假车数据冒充 102 秒对抗历史。

[原始对抗审计](results/lanes/audit.json)　·　[接近与位置误差](results/lanes/scout.json)　·　[净距与变向拆分](results/lanes/residual.json)　·　[旧模型接口](watch_use.md)
