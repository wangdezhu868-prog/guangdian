# 对手横穿后，短暂直行能保住原路线吗

[双轨回放](results/cross_drive/replay.html) · [24 条轨迹的结果](results/cross_drive/matches/summary.json) · [决策](cross_guard.py) · [闭环及核验](cross_drive.py) · [测试](test_cross_drive.py)

**只能减少眼前的横移。原路线仍在 900 ms 被换掉。** [固定车位复盘](crossing.md)把两处依赖旧位置的判断分开了。600 和 750 ms，局部控制器沿原路点发横移请求。它还缩短了路线期限。900 ms 提交新路线，目标从原来的 (750, 1000) mm 换到另一条纵坐标。这里先只改送入下位机模拟器的请求，保留原推理与规划记忆，测清只改执行层的实际效果。

## 回放里看哪几拍

- 默认选择“刹车折返”和 600 ms 放行。两组对手都在 350 ms 留下最后一次定位，450 ms 由策略接收。600 ms 时本车中心仍为 (450, 1000) mm，前方对手实际已横向离开，但继续走与随后折返共享相同可见历史。
- 前进一拍后主动清零，最终只前移 13.14 mm。逐拍复核能在 750 ms 再走一拍，到 900 ms 横移从 −35.63 mm 变成零，前移 35.63 mm。此刻原规划器仍已改路。1200 ms 时前移 57.70 mm，之后又被新路线拉回了一些。
- 比较“450 ms 放行”的两种对手。车辆先按新鲜定位避让，600 ms 带侧向速度复核。即使没有新定位，两个分支 900 ms 的新路点 Y 分别为 1850 和 520 mm。合成画面变化可以通过相机其他输出影响策略。仅凭差异无法证明网络识别了对手意图。
- 全程自由起步时，四种控制都未得到有效定位。车辆径直前进，980 ms 后越出相机夹具支持的近距范围。该组只证明没有定位时不会凭空触发，不能把没有重获和没有碰撞延伸至截断之后。

## 600 ms 放行，折返对手

| 执行 | 600 / 750 / 900 ms | 900 ms 位移 X、Y | 1950 ms 位移 X、Y | 328 mm 外最小采样余量 |
|---|---|---:|---:|---:|
| 原避让 | 原请求 / 原请求 / 原请求 | 0, −35.63 | 0, −347.46 | 147.00 |
| 等候 | 零 / 零 / 原请求 | 0, 0 | 0, −258.06 | 147.00 |
| 直行一拍 | 直行 / 零 / 原请求 | 13.07, 0 | 13.14, −258.06 | 133.86 |
| 逐拍复核 | 直行 / 直行 / 零 | 35.63, 0 | 47.96, −205.90 | 88.29 |

表内长度均为 mm。最小余量为每 5 ms 的两车中心最大轴向距离减 328。另逐段检查相对轨迹是否穿过 294 mm 足迹或 328 mm 保护区，记录范围内均未穿过。该表中只有等候在 1800 ms 重新定位。逐拍复核虽然少横移 141.56 mm，但把停车余量也压小了。**当前保留原近端避让**。下一次应把受限直行与路线到期后的候选选择同时做配对试验，并用重新定位延迟、接触与得分评价。

## 约束和借鉴

参考 [Fox、Burgard 和 Thrun 的动态窗口法](https://publications.ri.cmu.edu/the-dynamic-window-approach-to-collision-avoidance)中按动力约束筛选可刹停动作的思路，以及 [Nav2 Collision Monitor](https://github.com/ros-navigation/navigation2/blob/main/nav2_collision_monitor/src/collision_monitor_node.cpp) 的短时轨迹检查。复用项目 [SkillLibraryCPU](../strategy_v2/portable/skills.py)、[相对运动检查](../strategy_v2/mini_corridor.py)、[GMR](../hardware_v3/electronics/gmr.py) 和 [受力参考](../strategy_v2/mini_grip_ref.py)。这里只比较几种离散动作，没有完整移植动态窗口速度搜索。

只处理红方 8 号侦察技能仍有前向路点、本拍没有新定位、已消费的定位年龄大于 100 且不超过 450 ms、对方横向远离且当前请求可由局部避让复现的情形。先做 280 ms 相对运动检查，再计入上次指令仍生效的 10 ms、直行 150 ms、主动清零和驻留，共预测 1.2 s。按四向制动上限 80% 预测。允许对手沿横向任意折返，要求整段 X 间距仍大于 328 mm。对手朝本车的纵向速度按最近观测保持，未建模对手突然纵向加速和定位偏差。速度超出轮速预算时不尝试放行。若用 650 mm/s 的更高预算，[已在巡航时单拍前冲](crossing_brake.md)就可能令停位与折返路径重叠。

每条实际回放都用自己的请求、主机心跳、100 Hz 下位机目标和 5 ms 标准动力更新下一次里程计与前摄画面。后摄是固定背景，棋子与纹理也不是完整三维场景。策略输入来自双摄检测和原 ONNX，状态评估取模拟车速，不含测速误差。相机模型为合成夹具，0.30 m/s 轮速预算，理想锁航，零实车发包。这些片段不是完整对局，不提供胜率证据。

## 复核

~~~powershell
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
& $py -B -m rival_vision.cross_drive rival_vision/results/cross_drive/matches --verify-pixels
& $py -B -m rival_vision.cross_view
& $py -B -m pytest -q -p no:cacheprovider rival_vision/test_cross_drive.py rival_vision/test_crossing.py rival_vision/test_crossing_brake.py
~~~

第一条重新生成像素并复算执行、时序和动力。重新运行检测和策略需要本机模型。另建尚不存在的输出路径，用 `-m rival_vision.cross_drive tmp/cross_check --generate`。生成页面用 `-m rival_vision.cross_view --out tmp/cross_replay.html`，页面数据固定来自正式归档。
