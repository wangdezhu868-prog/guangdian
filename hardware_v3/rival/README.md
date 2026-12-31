# 单对手地面定位与跟踪

输入仅为**已去畸变图像**上检测器的观测、该帧曝光时刻的自车位姿及标定。输出毫米位置和毫米每秒速度。无电机接口。适合先在桌上回放，实车精度和端到端延迟待测。

## 从检测到场地

- 机械图采用前、左、上。视觉沿用 `vision.detect`，机器人本地 **x 向前，y 向右，z 向上**。场地 x 从 0 到 3000，y 从 0 到 2000。相机名 front / left / rear / right。光心名义坐标依次为 (116,0,240)、(0,−139,240)、(−116,0,240)、(0,139,240) mm。yaw 是自车前向相对场地 +x 的顺时针度数，在 +90° 时车头指向场地 +y。每帧先投影到本地，再按曝光姿态旋转平移。左右符号翻转仅在机械到视觉边界做一次。
- 每行字典包括 `camera,time_s,image_size_px=[W,H],confidence,contact_type,contact_uv=[u,v],contact_confidence`，像素原点在左上，u 右 v 下，均为去畸变后的像素。可附 `bbox_xyxy`，原始框触边、截断、遮挡和明显框外点均拒收。显式点两项置信度都要通过当前阈值。切勿把截断框手动缩到图内。
- 推荐 `contact_type="center"`，对应对方几何中心在地板的垂直投影，`contact_z_mm=0`。此点通常被车遮住，应通过已知几何标注训练。框中心像素不满足此定义。
- `near_face` 指近侧面底边中点。须有实测或可验证的 `half_depth_mm` 和从近面向车心的场地 `normal_cw_deg`。例如 B06 正对前相机，yaw 为零，法线 0°，半深 147。若误当车心，沿该法线产生 147 mm 偏差。对方车身角度、宽度不能由我方参数推定。只有明确对方与场地轴对齐时才考虑 `assume_axis_aligned=True`。无显式点时支持完整框底中点作为近面近似，要求接近正视且提高观测噪声，斜拍及角点存在系统误差。
- 若标定在棋面 z=17，按光心 C 将平面交点 P 改到目标高度 z，平面坐标使用 `Cxy + (Pxy-Cxy) × (Cz-z)/(Cz-17)`。自建地面标定请显式填 `plane_z_mm=0`。缺省 17 仅为兼容 electronics 模板。图像内但在标定四边形外、靠边不足 2 px 或估计主轴标准差超过 150 mm 的点都会拒收。像素噪声按 1.5 px、框近似按 4 px 除以置信度，结合投影雅可比、自定位及偏航先验。方差需随实测重新校准。

## 架上验证

先固定焦距、对焦、分辨率和裁剪，使用 OpenCV 相机内参及畸变模型将标定和推理图像统一去畸变。用 electronics/rig_targets.csv 录入 4 个拟合点与 6 个独立检查点，保存为 measured.csv。复测各光心并以视觉坐标写成 centers.json，格式如 `{"front":[116,0,240],"rear":[-116,0,240]}`，数值须实测。再复制 bench/targets/rival_ground.csv 填写 B06 近面地面中点，不要填车身顶部，前后各 12 点。以下命令在项目根目录运行，measured_cal 为新目录。

```powershell
python -m hardware_v3.electronics.calibrate_rig --input measured.csv --size 1920 1080 --out measured_cal
python -m hardware_v3.rival.bench ground_measured.csv measured_cal --centers centers.json
```

bench 检查前后 450/650/950/1100 mm × 横向 0、±160 mm，打印逐点误差、最大值和 RMS。仅装前路可加 `--cameras front`。这只验证 B06 近面投影。电子模板覆盖范围有限，1100 mm 的车心投影可能超出标定区，即使近面通过也不能外推，远距离需另做覆盖远端的标定和独立留点复测。相机支架、俯角、裁剪或焦距改变后重新标定。

## 干运行接线

使用本项目的 `GroundDetector.detect` 时，传入标定分辨率的**未补边、已去畸变 uint8 BGR 原图**。检测器内部整幅缩放到 320×192，并把输出框和关键点还原到输入分辨率。直接读取原图标定，不做额外缩放、补边或二次坐标变换。

- 分辨率不同时，原始观测附有 `detector_size_px=[320,192]`，请在队列或跨机传输时保留。缺少该字段的旧观测默认在标定分辨率上直接检测。投影使用原图坐标，置信度门限之外的像素条件、标定区边缘距离、雅可比步长与观测噪声按检测网格计算。例如 1920×1080 下每个检测像素在原图横向占 6 px、纵向占 5.625 px，不能直接把检测噪声当作原图 1.5 px。这里延用模型的整幅宽高比例坐标约定，仅适用整图缩放。不同分辨率下仍需实测验证畸变和主点。
- `CameraStack`、`track_eval` 与 `capture_eval` 均沿用所选检测器的置信度阈值。当前 `paired_cut/threshold.json` 的实际工作阈值为 **0.45**，属于探索性选择。单独构造 `RivalTracker` 或直接调用 `CameraPlane.project` 的默认值仍为 0.60，与检测器串联时请显式传入 `min_score=detector.threshold`。检测器允许中心至多超出框底 4 个检测像素，跟踪投影再收紧为 3 个，故最终上限为 **3 个检测像素**。原有 320×192 两阶段规则不变。

```python
import json
from pathlib import Path
from hardware_v3.rival.tracker import RivalTracker, PoseBuffer
from rival_vision.infer import GroundDetector
from strategy_v2.mind_camera import combine

read = lambda p: json.loads(Path(p).read_text(encoding="utf8"))
centers = read("centers.json")
cals = {k:read(f"measured_cal/{k}.json") for k in ("front","rear")}
detector = GroundDetector()
# 每路图像用 detector.detect(rectified_bgr, camera_name, exposure_s) 生成该路列表。
poses = PoseBuffer()
tracker = RivalTracker(cals, centers=centers, min_score=detector.threshold, sigma_accel=4500.)

def on_pose(loop, t, x, y, yaw_cw_deg):
    if poses.push(t, (x,y,yaw_cw_deg)):
        loop.pose(t,(x,y))

def on_group(loop, frames, detections_by_view, now):
    # frames[k] = (曝光秒, 已按曝光姿态转好的棋子 field packet)
    packet = combine(frames)
    times = {k:frames[k][0] for k in packet["views"]}
    rows = [d for k in times for d in detections_by_view.get(k,[]) if d["camera"]==k]
    return tracker.ingest(loop, rows, poses, now, packet, view_times=times)
```

仅当其他检测器在缩放图上返回像素时才使用 `rig.resized_calibration`。例如 1920×1080 整图缩到 320×180 后上下各补 6，可用 `rig.resized_calibration(cfg, (320,192), content_xywh=(0,6,320,180))`。中心裁切、电子防抖或模型框还原使用其他约定时，先逆变换到标定像素并校验。模拟使用 `ideal_calibrations()`，默认匹配 rival_vision.scenes 的 320×192、102°×67°、俯角 31° 针孔。前路场景的 (x,y) 相对光心，对应机器人 (x+116,y)。有实测机器人平面到像素的 3×3 单应矩阵可用 `rig.from_homography(H, [W,H], corners_uv, plane_z_mm)`，四角须依序且处于已验证区域。

- 所有生产者使用同一局内单调时钟，双机首先测量时钟偏差。时间取曝光时刻，不能改成推理完成、网络到达或控制 tick 时刻。姿态必须有同时测量或 ≤100 ms 两侧样本，禁止外推。单线程串行调用这组回调，或外部加锁。切局时排空旧帧并分别 reset 跟踪器、姿态缓存、SensorLoop。
- 相机间允许 35 ms 偏差。按各自曝光姿态投影后补偿到最新有效观测时刻。相距超过 120 mm 的冲突组拒收。同一时刻多视角只算一次确认，至少两次相隔 ≥15 ms 才发布。默认拒收 ≥300 ms 旧帧，≥450 ms 重建轨迹。无新观测返回 None，永远不把外推位置标作新测量。可从 `tracker.rejected` 查原因。
- 常规局借用 SensorLoop.radar 作为唯一对手通道，来源是视觉，保留 fix.time_s。避免另一个生产者覆盖。金球只经 camera，若有效对手曝光早于本组棋子时间则传空，保持单一时间语义。控制循环独立 tick，不能将未确认当成对方静止或离场。

## 确定性 CPU 压测

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -m pytest -q -p no:cacheprovider hardware_v3/rival rival_vision/test_camera.py
python -m hardware_v3.rival.stress --output hardware_v3/rival/stress.json
```

`test_fullsize.py` 对相同检测头输出、同一物理标定在 160×96、320×192、640×480、961×539、1920×1080 下比较毫米位置、协方差、速度和门限。这里只检验像素单位换算。实际图像缩放、模糊和裁剪会影响网络预测。

压力实验为 20 Hz、320×192，四路合成关键点，各 2400 帧。单轴像素噪声 σ1.5、位姿 σ12 mm 和 0.9°、随机掉帧 13%、离群扰动 5.5%、6 次连续 700 ms 遮挡、随机过期组。各行仅在该行已发布的相同时刻比较，单路取固定顺序首个可投影点。只模拟点可见，未包含真实网络、完整轮廓遮挡或镜头残余误差。

|观测 / 加速度噪声 mm/s²|发布数|单路位置 P95 mm|跟踪 P95 mm|两帧差分速度 P95 mm/s|跟踪速度 P95 mm/s|
|---|---:|---:|---:|---:|---:|
|虚拟中心 1300|1871|52.15|32.08|1427|165|
|已知近面 1300|1865|42.37|27.30|1179|155|
|虚拟中心 4500|1870|52.77|38.69|1450|353|

近面使用已知半深和法线，未补偿 P95 为 176.99 mm。三组均无过期发布，最长 0.8 s 无确认。单看误差会漏掉这些空档。

另做每秒一次 ±800 mm/s 瞬时横向反转，共 35 次。连续两帧速度在新方向超过 200 mm/s 算恢复，含模拟处理延迟 25 ms。默认 1300 发布 56.11%，P95 恢复 725 ms。4500 发布 99.58%，P95 为 275 ms。急变跟踪可先用 4500，平滑轨迹速度噪声更大。瞬时反转是压力边界，需用真车加速度与曝光日志复调，不能由此推导胜率。

## 算法依据

以 [SORT](https://arxiv.org/abs/1602.00763) 的逐帧预测校正为基础，将状态改为场地 x、y、vx、vy。单对手无需外观重识别。[Deep SORT 开源滤波器](https://github.com/nwojke/deep_sort/blob/master/deep_sort/kalman_filter.py) 展示了马氏距离门控，此处采用二维卡方 99% 阈值 9.21034。[FilterPy](https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/kalman_filter.py) 给出 Joseph 协方差更新。多视角共享位姿误差，按 [Stone Soup 的协方差交集](https://stonesoup.readthedocs.io/en/latest/auto_examples/trackfusion/Track2Track_Fusion_Example.html) 等权融合信息矩阵。图像校正参考 [OpenCV calib3d](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)。滤波代码为本项目适配实现，距离、噪声与时限是待验证的工程参数。
