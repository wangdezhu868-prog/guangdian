# 换路后，下一拍摄像头能看见什么

在[固定位置的三组回放](commit_playback.md)里，换路后速度请求一直相同。本次把上一拍的输出经过底盘限幅、量化与平滑，积分得到模拟里程计，再按曝光时刻的车位渲染双摄画面。**白方从 750 ms 开始执行另一条路线，1050 ms 首次出现请求速度差异，1350 ms 底盘限幅后的目标才有差异。**

## 白方的第一处分叉

下表取[三组动态合成记录](results/consumption/moving_white.json)和[逐拍复算](results/consumption/moving_white_audit.json)。时间从本局开始计算。两种主动切换条件在这个片段内触发时刻相同。

| 局时 | 实际采样或计算的内容 |
|---|---|
| 750 ms | 原 push 组保持 0 号回推，twice 和 two_fixes 切到 10 号冲刺。 |
| 1050 ms | 场地正 Y 向请求分别为 0.62848、0.65 m/s。两者都被同一轮速预算限制为车体左向 −298 mm/s。 |
| 1350 ms | 原组开始横移，试验组继续沿 Y 向靠近下一路点。底盘预览的前向和左向分量分别为 (−285, −13) 与 (0, −268) mm/s。两组从这一段开始使用不同的平滑目标。 |
| 1360 ms | 完成第一个 10 ms 的积分，两条模拟位置轨迹首次不同。 |
| 1400 ms | 两车以各自经过五次积分后的位置曝光。双摄原图摘要首次不同。 |
| 1485 ms | 这组画面完成 10 ms 接收及复制和假设的 75 ms 图像处理，可供下一拍使用。 |
| 1500 ms | 下一次策略决策首次读取不同的自车位置和新图。位置分别约为 (1488.0, 1316.6) 和 (1500.0, 1354.9) mm。 |

`first_change_ms.odom_mm` 比较的是**决策时刻**的里程计读数，每 150 ms 采样一次。渲染器在同一段内还读取曝光时刻的位置，保存在原始记录的 `moving_samples[].exposure.odom_mm`。因此 1400 ms 图像已经变化，1500 ms 才看到下一条决策位置记录。没有将未来位置回填到早先曝光。

白方每组有 22 个决策时刻和 21 对双摄画面。首拍尚无图，最后一次决策后不再生成无人消费的下一帧。对手在 300 ms 首次获得确认，此后连续 20 拍取得新定位。每拍定位年龄为 100 ms，按原始曝光到首次使用计算。连续有效只表示跟踪器发布并被策略消费，不代表定位误差已达实车要求。另见[红方记录](results/consumption/moving_red.json)和[复算](results/consumption/moving_red_audit.json)。每个分支独立截尾，只比较共同有效的时间段。

红方三组均在第 5 次决策后接近棋子而截尾。各有 4 对图像、3 次新定位，截尾前没有强制切换。加入串口和反馈时序后的结果见[完整时钟回放](moving_clock.md)。

## 哪些部分有实物代码依据

- [主程序](moving_view.py)用合成单调时钟驱动 [LiveShadow](live_shadow.py)，每次传入前后原始像素和本车里程计，分别运行棋子检测、对手检测与跟踪、金球 PPO、[原版 push 与两种切换条件](commit_playback.py)。换路后不同分支各自渲染和推理，不再强制输入相同。
- 复用 [command_frame](../hardware_v3/electronics/chassis_link.py) 的场地至车体坐标变换、默认 0.30 m/s 轮速预算、0.002 m/s 裕量和毫米量化。假定反馈及姿态始终新鲜。每 150 ms 在决策时直接更新一次预览，保持至下一次决策。与[每 40 ms 检查一次的 heartbeat_audit](closed_loop.md)时序不同，未模拟心跳间等待、传输或控制板接收延迟。无串口、无真实授权、发送帧数为零。
- 按 [D/GMR 固件参考](../hardware_v3/electronics/gmr.py) 每 10 ms 更新一次车体各轴目标。假定平滑后的目标速度可被无滑移、零偏航地执行，场地位置按每段目标积分。没有电机跟踪误差、轮地力、实际加速度、制动滑移与里程计漂移实测。
- [合成场景](moving_view_scene.py)复用 [14 枚棋的固定顶面](paired_fix.md)与[前方对手三维投影](scenes.py)。棋面按 17 mm 高度的标定单应矩阵从初始纹理重投影，每次都用初始纹理，避免反复重采样。前方对手按给定的场地轨迹和自车曝光位置重绘。视图仍为合成，前摄的装饰背景与后摄纹理没有统一的三维光照或完整遮挡关系。渲染标签、对手真值、棋子中心均不进入策略。
- 只覆盖首次接触前的自由运动。渲染器在 10 ms 网格检查 294 mm 方车与墙、半径 33.5 mm 棋子及对手保守包围盒。下一步可能重叠或超出前摄模型范围时，提前结束该分支。边界只决定样本终点，不提供策略特征。无法推断接触后走向、推棋效果和胜率。

## 独立复现

在项目根目录逐行运行，每行使用独立进程。生成画面和真实 ONNX 推理需要项目的已有模型与本机仿宋字体。归档复核无需加载 ONNX 或 Warp，检查原始档案摘要、动作来源、GMR 目标、积分位置、曝光时钟及三组分叉时刻。复算本身不重新推理图片内容。选用空闲输出路径。省略 `--conservative` 可只比较原 push 与 twice。

```powershell
python -B -m pytest -q -p no:cacheprovider rival_vision/test_moving_view.py -k "not inference"
python -B -m rival_vision.moving_view --demo white --ticks 22 --conservative --out tmp/moving_white_record.json
python -B -m rival_vision.moving_view --archive tmp/moving_white_record.json --out tmp/moving_white_review.json
python -B -m rival_vision.moving_view --demo red --ticks 22 --conservative --out tmp/moving_red_record.json
python -B -m rival_vision.moving_view --archive tmp/moving_red_record.json --out tmp/moving_red_review.json
python -B -m pytest -q -p no:cacheprovider rival_vision/test_moving_view.py -k inference
```
