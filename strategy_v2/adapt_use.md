# D54 和对手预测联调

[打开 896 个对手反应局面的离线复盘](../strategy_v2/results/adapt/review.html) · [独立比赛统计](../strategy_v2/results/adapt/audit.json)

包内所有例程均从解压根目录运行。运行 `python -m strategy_v2.adapt_verify` 会读两个合成画面，接着用程序给出的测量样例检查常规赛、超时恢复和金球通道。不使用摄像头、串口或电机。整车实测仍需独立急停、速度和制动距离校验。

## 相机桥与采集

- 前主摄 31° 保留原孔位，近摄俯角 54°。近摄只看棋子，避免对手车身截断后给出假定位。使用 [D54 双路采集](../hardware_v3/field/D54.md) 里的顺序分别做镜头标定、去畸变、棋面平面拟合和时间检查。组合台架用同一台 Pi 的两路 CSI，暂时不接后摄。三摄齐开需要另测电源、时钟、带宽和散热。
- [装配说明](../hardware_v3/near/README.md)中机械坐标的 y 正向为左，视觉坐标为右。原底盘四孔待实测。标定面为棋顶 17 mm。近摄以实拍有效区为准。D54 模板之外的区域不能当成已观察到的空地。
- `requirements.txt` 用于离线测试。真实采集需要树莓派系统的 Picamera2 与 libcamera。采集命令要求显式传入 `--pi`。图形点选需带 HighGUI 的 OpenCV，不能与 headless 版本混装到同一环境。

以下为已标定的静止台架回放。使用独立的第二版批量识字模型，未指定 glyph 时沿用 YOLO11n 原结果。模型只能在训练数据覆盖范围内尝试修正棋种，不可用于确认比赛结算。

```python
from hardware_v3.field.d54 import Pair
from hardware_v3.field.session import read
from rival_vision.glyph import GlyphBatch

pair = Pair("run_raw", "lenses", "plane")
glyph = GlyphBatch("rival_vision/results/glyph2/glyph.onnx")
stack = pair.stack(read("centers.json")["front"], glyph=glyph)
fixed_pose = lambda t: (800., 1000., 0.)
for views, ready in pair.frames():
    batch = stack.infer(views, fixed_pose)
    if batch is not None:
        print(ready, batch[3], len(batch[1]["pieces"]))
```

运动时使用曝光时刻插值的车身位姿。常规赛用 `stack.infer`。金球阶段用 `stack.infer_golden`，比主摄晚曝光的近摄不合入这一帧，没有主摄就不发布。真实曝光时间原样保留。金球对手读数与主摄曝光不一致时会被丢弃。两台相机不保证同一时刻曝光。

## 策略与诊断

```python
from strategy_v2.adapt_live import AdaptivePolicy
from strategy_v2.g5_watch import install
from strategy_v2.flow_stream import SensorLoop

car = AdaptivePolicy("red", profile="gain")
watch = install(car)
loop = SensorLoop(car)
```

在同一局内时钟下，把位姿交给 `loop.pose(t, (x, y))`，调用 `stack.publish(loop, batch, pose_at, now)`，独立控制线程每 150 ms 调用 `cmd = loop.tick(now)`。每次按当前时刻读表。不能把推理起点当作完成时刻。停采、排空旧数据、清空位姿历史和 `stack.reset()` 后，再调用 `loop.reset(golden=True)` 开始金球。时钟回零必须与该轮 reset 对应。

- 默认 read。gain 用旧的短时收益模型修正战术。switch 根据行为分布从两者中选，但本次对局没有充分分开两种动作。react 是识别对方是否会跟随后再选择的实验版，尚不应作为默认。
- `forecast_direction` 给出暂缓新战术假设下三个时距的对手方向。每个方向是到该时距前最后 0.90 秒对手请求速度的主方向。`change_vs_base_3s` 是其他动作相对暂缓战术的变向估计。`draw_3s` 和 `recall_3s` 给出两条路线的边际概率。`response_table_3s` 用这两个边际约束四种情况的估计，分别为都没发生、只在出招时发生、只在暂缓时发生和都发生。固定边际只能保证算术一致，不能保证校准。`raw_react_advantage` 是已冻结 react 使用的另一组原始配对输出之差，方向可能与边际差相反。四格估计只用于诊断，不改变已对抗的策略。
- `reference_behavior` 给出八类仿真对手的相似度分布，不是车手身份。超时会停车，恢复时清除历史。模型输出不含真实裁判分数。
- 金球仍用原 PPO。用 `watch.history.get("5.10")` 与 `watch.history.get("6.00")` 读取对 7.95 秒前结果的预测。缺观测或控制节拍不齐时允许没有结果。概率只作观察，不触发转向。

研究开局可以使用 `strategy_v2.opening_live.OpeningPolicy("red", opening="wait")`。仅在 20.00 至 20.15 秒的首个窗口、原 read 已经选择侧翼引离且观测新鲜时，才换成 4.8 秒的基础推进。wait 期间仍执行原有底层推行和守门控制。direct 为直攻对照，默认 read 不介入。实际触发取决于时钟是否落在窗口内。只用来和原策略对照。

## 两路都复核棋种

[浏览全部 432 组棋带，切换镜头并筛选失败局面](../rival_vision/results/glyph2/lanes.html)

在上面台架回放代码中，构建 `stack` 的一行可以改为以下两行。沿用已验证的 Pair 和 GlyphBatch，两个镜头单独去畸变。主摄仍负责对手观测。视角之间有冲突时仍保留未知，不使用对手名单或未来棋面。

```python
from rival_vision.two_views import TwoViewGlyph
stack = TwoViewGlyph(pair.planes, centers={"front": read("centers.json")["front"]}, glyph=glyph)
```

在 [432 幅选带对照](../rival_vision/results/glyph2/lanes.json) 中，两路复核有 370 次选到最高分，原双摄有 326 次。场景为固定白方、两片独立的九枚棋及不推三个选项。每次推送按完整入区核算，没有接触动力学和对手。[原图示例](../rival_vision/results/glyph2/lanes_near.png)和[逐组估值](../rival_vision/results/glyph2/lane_rows.json)用于检查选错的原因。两路的实际计时和标定必须在台架重测。

[同局面开局复验](../strategy_v2/results/fork20/audit.json) · [双摄校准](../rival_vision/README.md) · [行为预测复核](../strategy_v2/results/adapt/explain.json) · [金球预警指标](../strategy_v2/results/g5/probe_metrics.json) · [近摄批量识别](../rival_vision/results/glyph2/audit.json)
