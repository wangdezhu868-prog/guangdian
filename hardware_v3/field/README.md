# 没有底盘时的双相机台架

本目录只处理图像、时间与标定。**真实采集唯一入口是显式传 `record --pi`**，仅适用于同一台 Raspberry Pi 的一或两路 CSI。其他命令只读文件或生成离线图，不访问设备、不载入电机接口。下面从项目根目录运行，例中目录均为新路径，已有数据不会被覆盖。

双摄都朝前、保留 31° 主摄并加 54° 近摄时，直接看 [D54 同机采集、标定和 NearStack 回放](D54.md)。[配套测点表](stock_d54.csv)的相机名是 front 和 near。下文 front 和 rear 的方法仍用于前后双摄。

## 先做离线复现

使用项目已有的 Python、NumPy、OpenCV、pytest 环境。图形点选需要带 HighGUI 的 OpenCV，可在电脑上完成。实拍才需要 Pi 系统的 Picamera2 和 libcamera。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -q -p no:cacheprovider hardware_v3/field
python -m hardware_v3.field.dryrun --keep field_sim --out field_report.json
python -m hardware_v3.field.session field_sim
python -m hardware_v3.field.calibrate export field_sim front field_sim/front.json --out field_sim_rect/front
```

[本机合成报告](synthetic.json) 用固定种子投影 800×512 棋盘，模拟焦距 475 px、径向和切向畸变，渲染像素后重新自动找角点。前 24 张、后 22 张均找到棋盘，留出视图外围点的 P95 重投影误差分别为 0.490 和 0.379 px。后路人为漏掉两次请求，报告复原两个缺口，配成 22 组。8 ms 双路时间差和 28 ms 最老帧到双路复制就绪时间均由模拟器注入。**这些数字不代表真实 Pi 性能或镜头精度。** 另有鱼眼点集、保护片参数变化、错误时钟、队列满、N45 与原桥混装以及 B06 测试。

## 第一步　采真实原图

1. 用 [台架的 B01 和生产相机桥](../bench/README.md)。记录镜头序号、桥型、俯角、保护片位置、照明和焦点。前后分别遮一下镜头并查看样张，确认枚举号对应真实安装位置。前后观察不同区域，这里只核对时间和各自内参，无法用无重叠画面测双目深度。
2. [A4 标定板](board_A4.svg) 横向 297×210 mm，100% 原尺寸打印，不适配页面。10×7 格、9×6 内角点、标称格长 22 mm。量取 100 mm 参考线及两轴格距，若打印变形先重打。贴平整硬板，保留四周白边。保护片如装车使用，最终标定也要带片、同位置同角度测。
3. 下例按 20 fps 采 600 次，每 20 帧留 1 张 PNG，每路约 30 张。每秒挪动棋盘一次，覆盖中心、四角和不同距离，绕水平、竖直两轴分别倾斜，保留完整白边。单人可分路拍标定板，再单独拍双机时序。示例 `--lens 1.5` 为手动屈光度试值，要根据真实成像选择并保持不变。固定焦镜头省略该参数。先确认磁盘空间，1920×1080 双路 60 张未压缩 BGR 约 373 MB。

```bash
python -m hardware_v3.field.record bare --pi --views front:0 --optics bare --lens 1.5
python -m hardware_v3.field.record covered --pi --views front:0 --optics coverA --lens 1.5
python -m hardware_v3.field.record back --pi --views rear:1 --optics coverA --lens 1.5
python -m hardware_v3.field.record timing --pi --views front:0 rear:1 --optics coverA --lens 1.5 --frames 1200 --save-every 20
python -m hardware_v3.field.session timing
```

同一次采集固定原始输出分辨率和目标帧周期，记录镜头、裁剪、曝光时长、请求序号（驱动提供时）及时间。双路各自独立取帧，复制每一帧，单独后台线程按设定抽样存图，队列满会标记。参数 `--size 1920 1080 --fps 20` 可调，所有后续采集要保持标定光学配置。相机自动裁剪变化、缺失曝光时间戳或自动对焦无法固定会中止。若取帧异常，保留原文件排查，另用新目录重试。

## 第二步　内参、玻璃与去畸变

```bash
python -m hardware_v3.field.calibrate fit bare front bare_front.json
python -m hardware_v3.field.calibrate fit covered front lenses/front.json --reference bare_front.json
python -m hardware_v3.field.calibrate fit back rear lenses/rear.json
python -m hardware_v3.field.calibrate fit covered front front_fish.json --kind fisheye
```

脚本自动创建 `lenses`。默认使用 OpenCV 五参数针孔模型。宽角镜头可对同一组样本另试四参数鱼眼。至少 16 张成功图，每第 4 张只做验证。每张验证图仅用中部 20 点估计姿态，另外 34 点投回原图，与实测位置比较。`--reference` 在相同带片留出图上另套用裸镜参数，比较 `reference_on_same_holdout.outer_px` 和 `validation.outer_px`。不要把不同相机、焦距或裁剪的差异归于玻璃。对强反光、重影、局部翘曲，应检查各帧误差、边角和图像，再处理光学问题。选择模型后再拍一批独立位置的 B05、B06 验证。

当前工程限值为训练角点横纵跨度均 ≥55%，棋盘法向两轴标准差 ≥0.06，训练 RMS ≤1 px，留出外围 P95 ≤2 px，有效映射面积 ≥94%，局部映射无折返。失败时查看 reject 和 undetected，不通过的模型不能导出。合成与实拍模型、光学标签、镜头、对焦、分辨率或驱动裁剪不匹配时拒绝回放。

## 第三步　近端棋面和对车地面

在台架拍另一轮 B05 标记。假设 `survey_raw` 前后两路均带 coverA。每一张照片可对应多个十字，单个靶可逐项挪动。去畸变 PNG 导出后在电脑上点选。

```bash
python -m hardware_v3.field.record survey_raw --pi --views front:0 rear:1 --optics coverA --lens 1.5 --frames 1000 --save-every 40
python -m hardware_v3.field.calibrate export survey_raw front lenses/front.json --out rect/front
python -m hardware_v3.field.calibrate export survey_raw rear lenses/rear.json --out rect/rear
python -m hardware_v3.field.survey template points.csv --mounts front:N45 rear:stock
```

[默认混装表](near45_stock.csv) 的 N45 光心名义坐标为前 124、高 240 mm、俯 45°，stock 为前或后 116、高 240 mm、俯 31°。可改 `front:stock rear:stock`，也可只列一路。N45 在 x=175、y=±100 mm 用 **直径 32 mm、高 17 mm 小靶**，避免直径 67 mm 的 B05 撞挡板。另一边 x=950、y=±780 mm，另留 10 点检验。后摄按车心旋转 180°。标记被挡或触边时不要猜点，需调整布置后重拍。

在 points.csv 的 image 列填写对应去畸变文件名，如 `front_000040.png`。点选每个十字，WASD 微调，回车确认，Esc 取消。也可直接把坐标填在 u_undist 和 v_undist。检查留出点最大误差 ≤10 mm 才生成 `plane/front.json` 等，直接供 CameraStack 使用。

```bash
python -m hardware_v3.field.survey click points.csv --rect rect --out measured.csv
python -m hardware_v3.field.survey fit measured.csv --rect rect --models lenses --out plane
```

另用 [B06 的 24 行地面表](../bench/targets/rival_ground.csv) 复制一份，加 image 列，点选近侧边与地板交点。以下示例假设地面图也在 rect 这次采集中。centers.json 填*实测*光心，按视觉的前、右、上坐标写，详见[对手定位说明](../rival/README.md)。机械表的 y 指左，工具只翻转一次。

```bash
python -m hardware_v3.field.survey click ground.csv --rect rect --out ground_measured.csv
python -m hardware_v3.rival.bench ground_measured.csv plane --centers centers.json
python -m rival_vision.capture_eval labels.csv plane centers.json held_out.json
```

最后一步另拍移除标记的真实对车，按 [labels.example.csv](../../rival_vision/labels.example.csv) 填相对去畸变图片路径和真实中心。N45 容易裁切高车顶部，标记为 clipped，近侧标记验证通过不等价于能看见完整车身。

## 时间报告与回放

`session.json` 保留全部事件。按 libcamera 的 Linux CLOCK_BOOTTIME 同一时钟，以首行曝光 SensorTimestamp 为源，计算曝光至请求返回 receive_ms、至 BGR 复制完成 copy_ready_ms。这里没有计入后续去畸变、推理和控制。滚动快门其他行有偏移。request_sequence_gaps 仅反映请求号缺口，缺序号返回 null。estimated_missing_periods 由曝光间隔除目标周期四舍五入估算，实际帧率变化也会产生差异。sample_skip 是主动抽样，writer_full 是存图队列溢出，不能与传感器漏帧相加。

按两路原始曝光时间最旧优先、单帧不复用，超过 35 ms 不配。front + near 另要求时差严格小于名义半帧。报告两路未配数量、已配绝对时差、最老帧等待至双方复制完成的时长。若相位与帧周期接近，时差分位数仅描述已配组，要连同未配数检查。回放只选有图片的行再配对，最老曝光距组就绪已达 300 ms 时放弃。乱序、重复或时钟异常拒绝回放。两台 Pi 的启动时钟不同，不能直接拼日志。

```python
from hardware_v3.field.calibrate import replay
from hardware_v3.field.session import read
models = {k: read(f"lenses/{k}.json") for k in ("front", "rear")}
for views, ready_s in replay("timing", models):
    # views 可直接传给 stack.infer(views, pose_at)
    # pose_at 需同一 origin_ns 的实测位姿，静态台架另行指定固定参考
    print(ready_s, {k: t for k, (t, image) in views.items()})
```

参考 [libcamera 曝光时标定义](https://github.com/raspberrypi/libcamera/blob/main/src/libcamera/control_ids_core.yaml)、[Picamera2 请求、像素格式与复制](https://github.com/raspberrypi/picamera2/blob/main/picamera2/request.py)、[异步取帧](https://github.com/raspberrypi/picamera2/blob/main/picamera2/picamera2.py)、[OpenCV 标定与角点](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)及[鱼眼模型](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html)。
