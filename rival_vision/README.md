# 赛题一 · 双摄对手定位实验

[横穿误绕和主机插零复验](phase_full.md)已完成 424 条双摄归档、174 条改动作重渲染和 70400 条 CUDA 执行回放。区分绕行请求、实际放行和车身位移。

**横穿后重新起步**　[对手框内缘、历史航点和临时折返](lane.md)复核 218 条合成轨迹。使用 [lane_shadow](lane_shadow.py) 从 PhaseShadow 日志逐拍核查正观测、旁路完成时间和内缘运动。仅诊断像素变化。

**前后双摄联调入口**　[在线接收采集图像和车载定位](live_shadow.md)可同时记录对手跟踪与本车策略建议。[用原始录像和车载位姿回放一局](closed_loop.md)可进一步核对限速与断流停机预览。两种接口均不驱动车辆。

**双摄时序诊断**　[mini-phase-0.18.0 的 PhaseShadow](phase.md)把主结果和前摄旁路按同一曝光时间关联，分开记录晚到、过旧、缺失和已读事件。可用 [phase_timing.py](phase_timing.py) 单独分析日志。只读采集不产生底盘指令。

**截边对手跟踪**　[mini-edge-0.17.0 实验与接入](edge.md)提供可选的 [EdgeShadow](edge_shadow.py) 前摄旁路。主检测失去地面定位后，可单独记录可见框和图像运动。18 条合成回放已复核，真实双摄和板端时延待测。默认主链路保持不变。

**近距模型对照**　[横穿后为什么还在让路](quality.md)汇总 1,552 张单帧评估、两次曝光测速、200 条主轨迹及折返失联案例。近距模型适合先做旁路比较。默认仍为 paired_cut 和原跟踪器。

[对手轨迹评估](shadow_eval.md)按真实曝光对齐独立参考，分别看定位、测速、决策时位置偏差和失联恢复。用[合成样本结果](results/shadow_accuracy.json)检查时间与计量单位。

前主摄加近摄的组合使用 [NearStack](near.py)，先看 [D54 标定说明](../hardware_v3/field/D54.md)。此时近摄仅识别棋子，金球用 `infer_golden` 以主摄时刻为准。可选 [GlyphBatch](glyph.py) 要显式传入 `rival_vision/results/glyph2/glyph.onnx`。下文的 paired_cut 仅指主摄识别对手的模型。

[逐帧比较 240 张装配图](results/viewer.html) · [预训练模型与许可](NOTICE.md)。在包根目录运行 `python -m rival_vision.latency` 可以测本机双视角串行和两线程推理的耗时。两种模式以相反顺序交替运行，逐帧核对输出，用同一组合成输入。此测试不含相机取帧、去畸变、跟踪和底盘通信。

本目录从一帧已去畸变的 BGR 图像估计一台对手的底盘中心在场地平面的投影。模型只见过合成图，适合架上检验。真实车身、现场光照和球门边缘的误差尚未测量。遮挡时模型可能给出错误位置，单帧置信度不足以授权运动。

## 从没有车到可以做实拍测试

实验默认选用 `paired_cut`，即第二版网络配第一版的 0.45 分数门槛。它在混合新图像中有较高覆盖率。另保留 v1 和 v2 原先各自按验证精度优先选出的配置。v2 原门槛 0.80 漏报较多。使用该程序前请在本地检查输入，联网与外部计算均非必需。

1. 按[标定台说明](../hardware_v3/bench/README.md)安装相机桥，使用高度尺和俯角规检查镜头初值。打印模板时保持 100% 实尺。先固定分辨率、焦距和曝光参数，测内参并去畸变。
2. 按[定位文档](../hardware_v3/rival/README.md)测棋顶 17 mm 平面的四角和留验点。标定程序采用相机原始去畸变图像尺寸。检测器内部缩放至 320 × 192 并映回输入图坐标。不要再加补边或二次缩放。使用 B06 标靶验证地面投影时只检查几何。B06 单独摆放不能验证机器人检测器。
3. 实拍识别测试需将一辆独立小车或具有完整车身的模型放到模板规定的中心点。按 [labels.example.csv](labels.example.csv) 保存实拍图，填写 full、clipped、absent。坐标沿桌面模板前正、左正，程序将其转为算法内部前正、右正。每张图片仅一行，空场与截边图片也应计入。只有前摄时可只保留 front 行。中心坐标要实量，不能用网络输出填写真值。
4. 将校准目录、相机光心文件与照片按示例置于本地。执行以下命令。CSV 中的图片路径相对于 CSV 所在目录。实拍结果写进新文件，已有同名文件会被保护。

```powershell
python -m rival_vision.capture_eval labels.csv measured_cal centers.json real_check.json
```

`centers.json` 用毫米表示光心相对车心的前、右、高，详见定位文档。输出检测数、通过几何检查数、定位误差不超过 150 mm 的数量、空场误收、截边误收和逐张误差。150 mm 取约半车宽以便比较模型，不是避碰安全距离。还应测近距离 75 mm 内比例和实际停止距离。

## 如何接入

[离线示例](verify.py)在总包根目录执行 `python -m rival_vision.verify`。红白双方各测 read、gain、strike 和金球，生成合成图像后走真实推理。示例中的棋子只有圆环，无真实棋种字形；棋子网络输出只用于检查数据通路。严禁把这里的联调结果解释为真实棋种识别率、实车吞吐量或整车安全证明。

```python
from hardware_v3.rival.tracker import PoseBuffer
from rival_vision.pipeline import CameraStack
from strategy_v2.gain_live import GainLivePolicy
from strategy_v2.flow_stream import SensorLoop

def create(team, calibrations, measured_centers):
    loop = SensorLoop(GainLivePolicy(team, profile="read"))
    stack = CameraStack(calibrations, centers=measured_centers)
    poses = PoseBuffer()
    return loop, stack, poses

def on_pose(loop, poses, t, x, y, yaw_cw_deg):
    if poses.push(t, (x, y, yaw_cw_deg)):
        loop.pose(t, (x, y))

def on_cameras(loop, stack, poses, frames, round_clock):
    # frames = {"front": (t_front, front_bgr), "rear": (t_rear, rear_bgr)}
    batch = stack.infer(frames, poses)
    return stack.publish(loop, batch, poses, round_clock())
```

- `calibrations` 为相机名到棋顶校准 JSON **内容**的映射，光心要实测。位姿缓冲需要曝光时刻的位姿，或由相邻实测位姿插值。使用同一局内时钟，推理完成后重新读表。不要把完成时刻当曝光时刻。摄像头生产者单线程调用 infer 和 publish，控制线程每 150 ms 独立调用 `loop.tick(round_clock())`。
- 相机图像同时输入现有 YOLO11n 棋子检测器与车底中心网络。多路只合并 35 ms 内的曝光。位置通过标定区域、几何误差、创新门限与两次独立曝光检查后才发布。常规使用 `loop.radar` 作为历史命名的二维目标通道，无需伪造雷达读数。金球必须与视觉包同一曝光时间。
- 停止生产者并排空旧帧后，依次调用 `poses.reset()`、`stack.reset()`、`loop.reset(golden=True)` 切到金球。过期和跨局数据不得恢复运动。正式控制仍需车载独立硬件急停和已验证的看门狗，本代码没有电机写入。
- CameraStack 的急转向参数为 4500。仅几何模拟中比 1300 更快恢复，速度噪声也更高。低时延与定位准确均须用目标硬件实测。相机丢失不发布纯预测位置，常规赛若连续 450 ms 未得到可靠的对手观测，策略会输出停止。前后摄存在侧向盲区。

## 模型依据

采用 [torchvision 官方 ResNet18](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py) 至第二残差阶段，按 [CenterNet Objects as Points](https://arxiv.org/abs/1904.07850) 与[官方损失实现](https://github.com/xingyizhou/CenterNet/blob/master/src/lib/models/losses.py) 的焦点损失、热图、局部偏移思路训练。这里将热图目标改为车底地面中心投影，同时回归四条框边偏移。每个视角只有一个对手，取单个热图峰。输入为 RGB 字节。约 77.6 万参数，CPU ONNX 推理无需 PyTorch。合成环境随机化借鉴 [Tobin 等的 IROS 研究](https://arxiv.org/abs/1703.06907)，有意保留外形变化、截边、相机扰动和空场。未复现论文的整套实验。
