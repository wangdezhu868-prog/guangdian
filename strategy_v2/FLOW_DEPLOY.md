# 预测式推棋控制器联调

解压到独立目录，在解压根目录启动。包内依赖 NumPy 和 ONNX Runtime。示例输入是静态示例棋阵，用于接口检查。车端必须用真实观测替换它。金球仍用原始相机 PPO。

```python
import json
from pathlib import Path
from strategy_v2.flow_live import FlowLivePolicy
from strategy_v2.flow_stream import SensorLoop

profile = json.loads(Path("flow_profile.json").read_text("utf8"))["profile"]
car = FlowLivePolicy("red", profile=profile)
loop = SensorLoop(car)
packet = json.loads(Path("vision_net/sample_plan_input.json").read_text("utf8"))
loop.pose(0., (360., 990.))
loop.camera(0., packet)
loop.radar(0., (2520., 800.))
command = loop.tick(0.)
print(command)
```

独立试验开关 `FlowLivePolicy("red", profile=profile, active_look=True)` 可让守门车在估分矛盾且对手较远时主动退开一次，等待新视角，受到威胁或达到超时就回防。每次重置都会清除此动作的使用记录。试验开关默认关闭。

## 直接使用相机图像

检测、对手跟踪和底盘控制可以独立运行。自带图像来自项目的示例标定场景，演示中的车位与雷达观测为接口测试值。安装 requirements-vision.txt 后，可在解压根目录运行 `python -m strategy_v2.flow_camera --device cpu` 检查图像、透视校正、YOLO11 识别、特征融合、预测和运动命令。若已有支持 CUDA 的 PyTorch 与 Ultralytics，可改用 `--device cuda` 运行检测。两条路径的预测与车端 BR2 均由 ONNX Runtime 执行。首次图像耗时含模型预热，不可当作稳定帧率。

```python
from strategy_v2.flow_camera import CameraWorker
from vision.detect import Calibration, read_json
from vision_net.infer import load_detector

detector = load_detector(device="cpu")
cal = Calibration(read_json("vision/example/calibration.json"))
worker = CameraWorker(loop, detector, cal)
```

在实际相机线程中调用 `worker.submit(exposure_s, image_bgr, pose=(x_mm, y_mm, yaw_clockwise_deg))`。队列只保留一个待处理画面，超出的旧帧会被替换。使用自车相机时改为本车标定文件，位姿必须对应曝光时刻。控制线程只调用 `loop.tick`，不等待检测。例程建议通过 `with CameraWorker(loop, detector, cal) as worker` 管理生命周期，在换场重置前退出上下文。检测线程发生异常时查看 `worker.error`，上层需停车。比赛包附项目原有的 Ultralytics 许可文件。

## 接入三路传感器

- 为每轮比赛建立统一的单调时钟。时间以秒计，从本轮开始计时。所有位姿使用场地坐标，x 向右、y 向下，单位 mm。蓝图、地图或底盘自身的坐标需先转换。白方传 `"white"`，算法内部做镜像。
- 在本车定位回调调用 `loop.pose(t, (x,y))`。需要传入定位后的车心，可使用里程计与雷达定位融合结果。此包不包含原始点云处理、编码器里程计或传感器标定。
- 视觉线程在曝光时记录时间和当时的位姿，把已标定的相机画面交给项目的棋子检测器。对每个新检测包调用一次 `loop.camera(exposure_s, packet)`。输入支持 `vision_net/infer.py` 的场地坐标输出，包括 `pieces` 和可选的 `visible_polygon_mm`。同一时间戳的多相机数据须先在外部完成去重和融合。没有新帧就不要提交，新的空画面可提交空列表。
- 对车跟踪线程调用 `loop.radar(t, (x,y))`。可传入第三个参数 `(vx,vy)`，单位 mm/s。不传时用相邻对车位置差分加平滑，仿真采用 150 ms 周期。不要在没有观测时反复提交旧位置。雷达与本车定位有各自的采样时间。
- 控制线程每 150 ms 执行一次 `loop.tick(t)`。每 300 ms 重新预测，期间仍根据新位置、威胁和技能状态判断是否改道。输出 `vx_m_s`、`vy_m_s` 使用场地系，单位 m/s。保持原航向的闭环由底盘完成。车头朝场地右且底盘使用前左坐标时，前进速度等于场地 x，向左速度等于负的场地 y。
- 顶层状态由 `intent` 指示。`free` 调用原 BR2，`hold` 就地停车，`return` 回己门，`scan` 退开复看，`raid` 侧路探门并尝试清棋，`deliver` 整带送分。`skill` 是实际低层动作，两者可不同。读取 `score_estimate`、`rival_prediction_mm`、`utilities` 和 `decision_reason` 可解释本次选择。效用 −999 表示该选项受限。规则覆盖仍会保留必要的避让、打断或已承诺的推送。预测值均有误差。
- 定位超过 300 ms、雷达超过 450 ms、相机超过 600 ms 未更新时输出停车。未提供初始观测、时钟不一致或控制调用间隔过长也会停车。恢复时重置策略记忆。底盘仍需独立超时刹车、限速、避碰和物理急停，进程停止时本接口无法继续发零速。实车上电联调前先断开电机检查单位和方向。
- 常规赛结束后停止传感器回调，清空迟到数据，用 `loop.reset(golden=True)` 开始新金球，时钟重新从零开始，此时对车坐标随 `loop.camera(t,packet,opponent_xy=...)` 传入。下一场常规赛执行 `loop.reset(golden=False)`。比赛中不依赖联网、口头指挥或遥控。

需要用旧方案做对照时，直接使用原 `PhaseLivePolicy(team, bank_after_s=20., bank_threshold=4)`。下文是原版控制库的字段说明。
