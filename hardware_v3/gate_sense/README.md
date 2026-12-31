# Mini 守门时怎样复核入区、出区与领先

**先控制盲区。** 四面推板不要求车头朝进攻方向。若把 D54 留给自家门，红方开局车头朝 −X，白方朝 +X，保持恒航向。贴门后最容易丢失的恰好是入区分界。车心离本方底墙约 383.5 mm 时，即使双摄都朝家，车板以外仍能通过的分界线也完全落在标定区外。此时看不见出门，不能累加历史进球，也不能凭一帧空图认为门已被清空。

**建议把“复看门线”作为一项独立候选动作做对抗复验。** 若行驶路径和回门时间允许，保持朝向，向场中平移到离本方底墙约 750 mm、y≈1000 mm，看完整门线，再决定是否继续外出。红车约 (750,1000)，白车约 (2250,1000)。在拥挤、对方已靠近或即将终场时，这次离门本身有风险。这里没有实车、胜率证据或自动驶离指令。

[第一轮通知](<../../第十五届全国大学生光电设计大赛通知（第一轮）7709066092906025232.pdf>)与本地[区赛参考细则摘录](../../tmp/rules_check.txt)的约束体现在下文。仅研究常规赛，终场静止后由裁判按己色棋完全进己门、不压线、直接接触比赛面判分。异色棋在己门计零，进球可被清出。红棋中心须满足 33.5 < x < 366.5，白棋 2633.5 < x < 2966.5，两门均要求 733.5 < y < 1266.5，单位 mm。实际线宽和边缘由实物核对。本模块不裁决金球、不接电机，赛中不用场外图像、通信定位、贴标或辅助设备。

## 硬件与可见性

沿用 [Mini light](../mechanical/README.md) 和 [D54 桥](../near/README.md)，294×294 mm 四面推板，前主摄 31° 位于 (116,0,240)，近摄 54° 位于 (137,47,240)，后摄 31° 位于 (−116,0,240)。这里遵循视觉系，x 向前、y 向右、z 向上，机械图中近摄 y 为 −47。上述是名义参考点，实车以实测光心和外参为准。

**本轮无需新增硬件。** 同一台 Pi 两路 CSI 可以先接 front+near，适合测看门和扫线。两路都朝家时，背后对手的视觉追踪可能中断。若需要对向观察，在两路里选 near+rear，或只用前后两颗 31°。near 只检测棋子，rear 可看场中对手。近摄自身看不远，复查距离较大时可能漏掉贴墙棋。三路常开要另解决采集资源、同步、质量和供电，这里没有默认增加三路。保持原顶板及线束范围，实车仍须全状态三个方向各不超过 300 mm、总质量严格小于 2.5 kg。超声或车载扫描只用于姿态、墙面和对车约束，高位波束不能识别 17 mm 高棋子。

[覆盖报告](coverage.json)按[标定模板](../field/stock_d54.csv)投影，底盘正中 y=1000，红方标准位姿，2 mm 步长。下表百分数以扣除本车方形板外扩一个棋半径后的可摆位置为分母。左右互换、侧移及俯仰误差需复测。分界列只指场中一侧 x=366.5，侧门另测。棋面完整要求半径 33.5 mm 的圆在同一个有效多边形内。

|方向与启用镜头|距底墙 mm|可见棋心|完整棋面|可见分界|
|---|---:|---:|---:|---:|
|车头向场中，front+near|383.5|0%|0%|0%|
|车头向场中，front+rear|383.5|31.15%|15.37%|0%|
|车头向家，near+rear|383.5|59.97%|45.09%|0%|
|车头向家，front+near|383.5|63.24%|47.86%|0%|
|车头向家，front+near|550|91.79%|82.32%|62.03%|
|车头向家，front+near|750|100%|100%|100%|
|车头向家，near+rear|750|69.21%|58.18%|98.12%|
|车头向场中，front+rear|750|100%|100%|100%|

这些比例只描述几何上限。实车朝申报姿态摆好后，先把测试棋放在 x=330、366.5、400 及两条侧边界附近，每个位置轮流测试，含左右两端。测空门、单棋、密堆、遮挡和斜推。改变 y 到 1130 再复查。严禁把上表当作检测准确率。

## 标定、姿态与接入

1. 按 [D54 同机标定](../field/D54.md)锁定焦点和裁剪，采带保护片的棋盘、实测 z=17 mm 四角与留出点，使用 field.survey 导出绑定参数。不要把棋面单应直接用于地面。若用 near+rear，先在 field.record 选择实际相机索引和对应焦点，模板用 `--mounts rear:stock near:D54`，不启用 front+near 专用的同步模式。此配置由业务层自行装配 NearStack，下面离线 Pair 入口只接 front+near。
2. [车体定位](../../LOCALIZATION.md)用四向墙距或车载扫描配合里程计与 IMU。车心 x、y 为场地 mm，航向是从场地 +X 顺时针的度数。高频送入 [PoseBuffer](../rival/tracker.py)，每个曝光必须有相邻实测值覆盖，默认不跨 100 ms 缺口。原始时钟同机 CLOCK_BOOTTIME，曝光用 SensorTimestamp，减相同 origin_ns 转秒。两摄分别用各自曝光时的姿态。禁止拿完成时刻、估计轨迹或旧照片刷新时间。
3. 预算默认含投影 8 mm、定位 12 mm、偏航 1° 导致的横向误差、线边 2 mm、曝光和运动 3 mm。它们是仿真试值。先测静态留出位置、快推、刹停、墙距遮挡、转角和滚动快门，再用保守实测量替换 ErrorBudget。超出预算要退为未知。相机间偏差须 <25 ms，最旧曝光至可用须 <150 ms。对车遮挡函数只允许同源时钟下可插值的实测位置。没有足够新鲜的对车位置时传 None，occlusion_checked 会是 false。
4. 独立旁路读取同一批检测，保留 NearStack 的策略发布路径。示例中 stack 由现有程序创建，centers_xyz 为全部实际安装光心，clock 是同一轮时钟的秒值回调。新轮启动先 stack.reset() 再 audit.reset()，排空旧队列。两次观测不要并发改写观察器。

```python
from hardware_v3.gate_sense.guard import GuardAudit, challenge
from hardware_v3.gate_sense.observer import ErrorBudget

audit = GuardAudit("red", stack, centers_xyz, budget=ErrorBudget())
batch = stack.infer(views, pose_at)
record = audit.observe(views, batch, pose_at, clock, rival_at=rival_at)
# 只对同一轮、同一控制周期且未过期的策略输出做诊断
flag = challenge(record, clock(), result["lead_probability"], result["behind_probability"])
```

观测组含 NearStack 的 generation、packet、对车检测和摄像头时间表。缺姿态、跨轮、重放重复时间、外参投影与姿态不符或线位不合时拒绝。实际接入应保留原始记录，控制线程独立运行，不能让图像检查拖慢控制。固定频率策略若没有新预测概率，本周期跳过 challenge。

- `events` 提供 enter/leave、棋种、队色、两次可靠位置之间的候选过线时间区间和确认曝光时刻。仅在相同身份连续确认后触发。ID 只在一段连续跟踪内有效。消失、失配、压线、换色冲突、重复棋心和整组缺帧均不能直接报出门。
- `observed_points` 只是本组已识别、平面位置在区内的棋子名义分和。未见某色时这一项的零仅代表没有本组候选。棋子可能被叠起，远门常不在画面内。正式得分和领先值始终保留未知。模型的 lead_probability 与 behind_probability 是概率，不作分数相减。
- `positive_forecast_after_observed_departure` 表示最近一秒见到己棋离门，而先验仍偏领先。优先复看新鲜观测，保留原始概率和事件，不能据此直接切换守门或出击。另一侧得分未知、对手可能又把棋推回、模型本身有滞后。
- `raised_veto` 表示同一静止候选的往返视差更像叠棋。必须排除该候选作为加分依据。没有完整往返、目标移动或定位漂移时不确定。它不会修改原始诊断分和。

## 依据与局限

沿用 [YOLO11n](../../vision_net/infer.py) 与 [NearStack](../../rival_vision/near.py) 的检测和 [跨摄合并](../../strategy_v2/mind_camera.py)。跟踪基于 [SORT 论文](https://arxiv.org/abs/1602.00763) 和[开源实现](https://github.com/abewley/sort)的常速度预测与一对一分配，采用 [OpenCV Kalman](https://github.com/opencv/opencv/blob/4.x/modules/video/src/kalman.cpp) 和 [SciPy 线性分配](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)，在场地平面按棋心距离与身份矛盾代价匹配。两侧存在近似等价匹配时丢弃身份。最长连续关联间隔 200 ms，位置实测与滤波估计都跨过误差带才可确认，至少两次同侧确认。预测点不计分。对车位姿已知时以扩大的 300 mm 方形保守遮挡，未覆盖倾斜车体、密集进出及多层堆叠的全部情况。

[门线检查](line_lock.py)以实测光心将 z=17 mm 射线按 H/(H−17) 变到地面，用 [Canny](https://github.com/opencv/opencv/blob/4.x/modules/imgproc/src/canny.cpp) 和 [Huber 直线拟合](https://github.com/opencv/opencv/blob/4.x/modules/imgproc/src/linefit.cpp) 核验三条自然边缘。任一投影平移偏差超过 12 mm 时拒信整组，不自动修正导航。仅在门线完整、实场有足够明显的边缘时启用，缺证据时 lines 为空，不能视为通过。红白两侧 [8 组针孔渲染](lines.json) 均识别了设定的偏差状态，2 组遮挡返回未知。未测反光或赛场线宽。

[视差核验](parallax.py)假设同一静止棋的世界位置为 X，光心平面坐标为 C，高度 H，顶面高 z。投影到 17 mm 后得到 q = X + (z−17)/(H−z) × (X−C)。用单镜头往返观测的线性最小二乘估计 z，单程基线至少 260 mm，回到起点 40 mm 内，3.5 s 内至少 18 帧。仅在现有动作自然带来足够基线且棋子持续可见时使用。双镜头基线仅约 51 mm，上层与底层投影差约 4 mm，容易被误差淹没。[每类 200 个合成样例](parallax.json)中，320 mm 往返、坐标噪声标准差 4 mm 时，上层 198 个被否决、2 个未知。底层 197 个符合平面、3 个未知。噪声增至 9 mm 后上层全部未知。特意注入与运动相关的定位漂移后，上层 198 个会假装成底层。**视差只能提供反证，无法认定直接着地。**

## 可复现实验

[传感器压力报告](synthetic.json)使用 24 个固定种子、红白各半，每类 1,992 个时间组。20 Hz、双摄差 6 ms、定位偏置标准差 5 mm、角度偏置 0.4°、棋心噪声 4 mm。模拟检测后输出，复用现有合流与姿态插值。单帧对照同样用完整圆和严格分界，不靠消失触发。事件方向须一致且相对真实过线在 −100 到 +600 ms 内一对一匹配。下表按正确事件数 / 多报数 / 漏报数记录。

|注入场景|单帧|跟踪旁路|
|---|---:|---:|
|正常进出|47 / 1 / 1|48 / 0 / 0|
|侧线进出|46 / 2 / 2|48 / 0 / 0|
|24% 整组丢失、23% 单检测漏失、迟到和错色|48 / 0 / 0|26 / 4 / 22|
|过线时刻持续遮挡|40 / 8 / 8|0 / 0 / 48|
|始终在分界外 4.5 mm|0 / 429 / 0|0 / 0 / 0|
|定位沿深度偏 48 mm|24 / 24 / 24|24 / 13 / 24|

紧贴分界外侧时，单帧误判在区内的比例为 32.53%，旁路把全部 1,992 帧标为不确定，未报进球。此处没有获得可判定的精度收益。正常过线确认延迟中位 250 ms、P95 为 300 ms，另加推理与发布延迟。贴板时棋子始终在门内，旁路仅 39.06% 的帧给出入区候选。在上层叠棋场景，单独看平面投影仍有 97.59% 的帧会假报在门内。以上追踪实验未同时启用门线与视差，未验证实际 YOLO 分辨率、车辆动力学、比赛胜率或树莓派性能。

[领先信号审计](lead.json)构造 24 对本车完全相同的观测，己门都能看到一枚 5 分车，隐藏对门为空或有一枚 10 分将，两种真实分差分别是 +5 和 −5，均不能单独证实领先。另给定固定的领先和落后概率 0.72、0.18，模拟过线后预测未刷新。在曝光 3.006 s 时 24 条轨迹均已出门但还没有报警，3.306 s 时 24 条均报警。这是传感器时延测试，未用策略网络输出。

项目根目录使用 NumPy、SciPy、OpenCV、pytest 与现有推理依赖。所有输出路径需为新文件。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -B -m pytest -q -p no:cacheprovider hardware_v3/gate_sense
python -B -m hardware_v3.gate_sense.geometry --out sweep_check.json
python -B -m hardware_v3.gate_sense.stress --out stress_check.json
python -B -m hardware_v3.gate_sense.line_lock --out lines_check.json
python -B -m hardware_v3.gate_sense.parallax --out heights_check.json
python -B -m hardware_v3.gate_sense.lead_audit --out lead_check.json
python -B -m hardware_v3.gate_sense.guard run_raw lenses plane centers.json poses.json --team red --out gate_run.json
```

最后一行仅回放真实 D54 存图。centers.json 是 `{"front":[116,0,240],"near":[137,47,240]}` 这样的实测光心表。poses.json 是 `{"source":"pi","clock":"CLOCK_BOOTTIME","origin_ns":123456789,"poses":[[0,750,1000,180],[0.01,750,1000,180]]}` 这样的连续实测序列，取同一 session 的 origin_ns 和全程实际车姿。回放按本机推理耗时累加队列等待，未建模里程计上报延迟、解码和控制线程。未安装真机，不能把回放时序当作车载实测。
