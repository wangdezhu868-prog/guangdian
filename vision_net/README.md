# 单帧 14 类象棋检测

采用 **Ultralytics YOLO11n Detect**。保持官方网络结构、训练损失和训练器，基于官方通用权重对黑底红字／白字的七种棋分别微调，共 14 类。训练后融合模型有 2,584,882 个参数。每张图固定一次 512 × 512 前向，输出 `[1,18,5376]`，再进行分数筛选和非极大值抑制。单帧与闭环入口均支持 `--device auto|cpu|cuda`。使用随附权重时，支持 CUDA 的环境自动选择 Ultralytics FP16，CPU 环境使用 ONNX Runtime FP32。[模型说明](https://docs.ultralytics.com/models/yolo11) · [检测训练 API](https://docs.ultralytics.com/tasks/detect/) · [官方初始权重发布](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

考察过的象棋专用开源项目中，TheOne1006 的识别器先对齐棋盘，再输出 10×9×16 布局，适用于固定格点。VinXiangQi 用 YOLOv5 处理游戏窗口截图。本工程需要黑色棋体、任意位置、任意旋转的实体棋，采用官方整帧自由检测器，用赛题图示及字形渲染数据训练分类头并同时微调整网。[实体棋盘识别原作者](https://github.com/TheOne1006/chinese-chess-recognition) · [VinXiangQi 原作者](https://github.com/Vincentzyx/VinXiangQi)

## 直接运行

项目根目录执行，下例使用现成权重，无需联网、Torch 或重新训练。

```powershell
python vision_net/infer.py vision/example/camera.png --calibration vision/example/calibration.json --output vision_net/sample_plan_input.json --overlay vision_net/recognition.jpg
```

车载标定使用 `frame=robot` 和曝光同步的 `--pose X_MM Y_MM 顺时针角度`。单应变换以棋面高度的平面标定。输出棋心采用左上原点、向右 x／向下 y 的场地毫米，现有规划器和多帧关联器均可直接读取。上车时持久化实例以复用推理会话。[标定说明](../vision/README.md) · [示例识别叠图](recognition.jpg) · [本帧输入规划器的 JSON](sample_plan_input.json)

```python
from vision.detect import Calibration, read_json
from vision_net.infer import YoloDetector

detector = YoloDetector()
cal = Calibration(read_json("vision/example/calibration.json"))
# camera_bgr 为与标定分辨率相同的 OpenCV 图像
observations = detector.detect(camera_bgr, cal, pose=(x_mm, y_mm, yaw_deg))
```

默认框分数门槛 0.12、身份门槛 0.55。低于身份门槛的框保留位置和候选队色，棋种记为 unknown。网络联合分数用于证据强度，实物批次上的概率需要标定。相同颜色的同类棋超过官方库存时保留高分的已知棋种，其余置 unknown；完整棋盘和部分视野均可应用此上限。每个候选保留 `raw_kind`、`detector_score` 和 `reject_reason`。

在棋面平面上进行一轮棋心距离抑制。以每个棋心 5 mm 测量误差作为初始工程假设，若两中心相距小于 67−2×5 = 57 mm，将两者视为同一平面棋子的重复候选，保留网络高分框。可用 `--center-error-mm` 按实测调整，叠放和严重倾斜图像可用 `--no-physical-nms`，非比赛棋组用 `--no-inventory`。示例图有一个弱框的中心距最近真值 32.5 mm，此步将 33 个候选中心减为 32 个，原框记录在 `suppressed_overlaps`。全部物理筛选都要求有效标定。

## 一枚与三十二枚的算量

每种数量准备 8 张 512×512 输入，预热后交错重复测试各 48 帧；以下为耗时中位数／P95（ms）。CPU 用 AMD Ryzen 7 7840H、ONNX Runtime 1.31.1、4 个计算线程、batch=1，包括图像缩放填充、BGR 转 RGB、归一化、推理、筛选和 NMS。GPU 用 RTX 4060 Laptop 的 PyTorch/Ultralytics 官方 FP16 预测器，包含数据传输、NMS、回传和 CUDA 同步。表内未计相机曝光、磁盘读图、标定映射与跨帧跟踪。

| 运行方式 | 权重大小 | 1 枚 | 8 枚 | 32 枚 |
|---|---:|---:|---:|---:|
| CPU ONNX FP32 | 10.51 MB | 23.09 / 24.14 | 22.96 / 23.92 | 23.47 / 24.53 |
| CPU ONNX INT8，Conv QDQ | 3.09 MB | 41.00 / 44.57 | 41.04 / 44.62 | 41.54 / 44.74 |
| CUDA FP16，PyTorch | 5.46 MB 检查点 | 12.59 / 16.31 | 12.33 / 16.10 | 12.40 / 16.41 |

同一块桌面 CPU 上 FP32 快于这里的 INT8 QDQ 图。INT8 使用前 48 张训练图静态校准，可用于具备适配后端的平台实测。以 12 张 1000×840 合成透视图额外测试了完整 FP32 接口，含图像校正、检测、候选去重、库存检查与坐标变换，中位数约 28 ms。上述测试没有车载 ARM/NPU 的实测数据。[FP32 明细](fp32_report.json) · [INT8 明细](int8_report.json) · [GPU 明细](gpu_report.json) · [量化方法](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

## 识别质量与错将风险

训练用 320 张人工渲染的黑底棋场景，种子自 10000 起，使用黑体、楷体、通知图示的简繁体棋字、无格点布局、旋转、大小和亮暗变化。独立 24 张同字体库验证图用于选 checkpoint。40 轮最后一轮官方验证 mAP50 为 0.9933。这一指标只用于检查训练过程。[训练曲线](training_curve.csv)

在 32 张未见种子、未入训练的仿宋体合成图上，每张随机放 32 枚。为测试所有类别，这组按 14 类均衡抽样，未强加每阵的法定数量。用 IoU ≥0.5 的一对一匹配核验 FP32，1024/1024 枚定位、队色均正确，0 额外框。含真帅将 154 枚。

| 身份阈值 | 队色和分值均正确 | 报出身份但错误 | 拒识 | 确认真帅将 | 误报帅将 |
|---|---:|---:|---:|---:|---:|
| 0.55 | 917 / 1024 | 91 | 16 | 138 / 154 | 31 |
| 0.85 | 877 / 1024 | 61 | 86 | 134 / 154 | 24 |

这里正确计分也计入同色同分的等价棋种（如马／炮），此组上该计数恰与棋种完全正确数相等。INT8 在相同 0.55 门槛上有 898 枚给对分值，113 枚报错身份，13 枚已匹配棋被拒识，另有 1 个多余框。训练部署默认继续使用 FP32。

独立透视渲染器的 12 局均按赛题每色 16 枚的**真实库存**布棋，共 384 枚。全部定位和阵营正确，无多余最终框。以 20 mm 匹配半径统计，棋心误差 P95 为 0.87 mm，使用了生成场景的理想标定。

| 12 局真实库存合成棋阵 | 队色和分值均正确 | 错误身份 | 拒识 | 确认真帅将 | 误报帅将 |
|---|---:|---:|---:|---:|---:|
| 原始检测，0.55 | 353 / 384 | 26 | 5 | 19 / 24 | 6 |
| 按库存排序＋棋心间距筛选 | 347 / 384 | 9 | 28 | 18 / 24 | 3 |

库存检查把 23 个超量身份降为未知，也拒掉了 6 枚原先分类正确的棋。当前模型仍会将普通棋误报为 10 分，策略应保留识别强度和短时多视角观测。图像基准全为合成数据；镜面反射、运动模糊、高角度遮挡、印刷批次、圆盘叠放下的性能均须用实物分组验证。[完整透视测试](camera_report.json)

## 从上游代码复现

推理端需要 NumPy、OpenCV、ONNX Runtime。本机默认 Anaconda Python 已可直接运行。训练端实测 Python 3.12、Ultralytics 8.4.104、PyTorch 2.13.0+cu126、RTX 4060 Laptop。架构、损失、权重加载、优化器和 ONNX 导出沿用上游。赛题适配在数据渲染、14 类标签、标定、库存上限和评估。数据生成额外需要 PyMuPDF、Pillow、PyYAML 及 CJK 字体；默认 Windows 字体路径可在 `data.py` 参数中修改。重新训练用的官方起始权重已随项目保存。源文件以 SHA-256 记录。[权重清单](weights.json) · [开源许可证](LICENSE-ultralytics.txt) · [官方导出接口](https://docs.ultralytics.com/modes/export/)

```powershell
python vision_net/data.py
& 'D:/CondaEnvs/yolo/python.exe' vision_net/train.py
$env:PYTHONPATH='E:/guangdian/vision_net/.runtime/export_packages'
& 'D:/CondaEnvs/yolo/python.exe' vision_net/export.py
$env:PYTHONPATH='E:/guangdian/vision_net/.runtime/ort_packages'
python vision_net/quantize.py
Remove-Item Env:PYTHONPATH
python vision_net/evaluate.py
python vision_net/evaluate.py --model vision_net/xiangqi11n_int8.onnx --output vision_net/int8_report.json
python vision_net/camera_test.py
& 'D:/CondaEnvs/yolo/python.exe' vision_net/gpu_benchmark.py
```

在另一个环境中，直接把 `onnx==1.18.0` 和 `protobuf` 安装到导出解释器，把 `onnx==1.18.0`、`ml_dtypes`、`onnxruntime` 安装到量化解释器即可省略 PYTHONPATH 操作。实拍微调可沿用 `train.py --weights vision_net/xiangqi11n.pt --data 标注.yaml`，标签顺序使用 `data.py` 中的 CLASSES。按棋子批次、拍摄日期或视频拆分训练／验证／测试，并单独统计压门线附近的棋心误差。

## 用本机显卡运行整场

工程的 `.venv-gpu` 继承已有 CUDA 版 PyTorch 和 Ultralytics，另装 Pymunk 与 SciPy 以运行闭环。以下命令从工程根目录启动一场对抗和同棋阵检测测试。

```powershell
& '.\.venv-gpu\Scripts\python.exe' neural_match.py --device cuda --red poach --white intercept --seed 9200 --out win_lab/results/neural_gpu
& '.\.venv-gpu\Scripts\python.exe' vision_net/camera_test.py --device cuda --output win_lab/results/neural_gpu/camera.json
```

若要重建本机这个环境，先用 `D:/CondaEnvs/yolo/python.exe -m venv --system-site-packages .venv-gpu` 创建，再用新环境执行 `-m pip install pymunk==7.3.0 scipy`。普通 Anaconda 解释器安装的是 CPU 版 PyTorch。显式 `--device cuda` 会在执行时检查模型参数和输出张量的设备。

两个后端在相同的 12 个合成棋阵中都定位了 384/384 枚棋，阵营全部正确，最终分值判对 347 枚，9 枚判错，28 枚拒识。逐帧完成校正、检测和筛选的中位数是 CPU 28.21 ms、GPU 17.65 ms。一场 480 帧的局部像素闭环在 GPU 上以 0 比 0 结束，CPU 版本的同种子常规赛为 5 比 14。每次选择都会改变后续相机画面，两条轨迹上的终场比分仅供复盘。[同棋阵 CPU 验证](../win_lab/results/neural_gpu/camera_cpu_same_frames.json) · [同棋阵 GPU 验证](../win_lab/results/neural_gpu/camera.json) · [GPU 闭环结果](../win_lab/results/neural_gpu/neural_match.json) · [CPU 闭环结果](../win_lab/results/neural/neural_match.json)
