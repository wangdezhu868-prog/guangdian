# 静态手推对手、刹停和近距余量复测

本目录只做台架记录和离线复核。未连接相机、底盘或串口。所有随包数字均来自合成数据。实测前不能从这里取一个所谓的安全车速或停车距离。比赛中移除俯拍架、光源和标记，场外设备及其标签不进入车载决策。

**需要同帧核实掉棋时**，在下方俯拍采集命令上添加 `--raw-folder`。同一批真实曝光同时用于顶标测量、光区对时和[载荷复核](../brake_fit/grip.md)。旧的仅角点模式保持可用。

## 可选同帧原片

此选项只改变俯拍记录方式。下文的空场停车、双机对时和设备条件不变。带棋记录仅供独立的轮组试验复核，不能代替空场停车验证。下例在已标定的 IMX296 俯拍主机上运行，参数仅演示命名，不代表已测曝光或灯区。

```bash
python -B -m hardware_v3.stop.capture --pi --lens trial/lens.json --out trial/top.json --run-id F-stop-5-1-stock --raw-folder trial/frames --fps 50 --seconds 12 --gain 1 --exposure-us 1000 --light-roi 80 80 24 24
```

1. 选择未存在的 frames 目录和 top.json 文件。双机对时须实测同一光区在原片中的坐标并保留前后明暗序列，只有同机同启动可省去光区。全分辨率 1456 × 1088、50 帧/秒时持续写入约 79 MB/s，12 秒约 951 MB。脚本按请求帧数和额外空间检查容量，写入速率和帧间隔仍须实测。
2. [采集模块](capture.py)在释放相机缓冲前拷出有效宽度的亮度平面，逐帧写入 raw.y8，记录原始纳秒时间、曝光时长、帧序号和保存时间。仅在正常关流后生成 metadata.json。若采集中断，缺少完整元数据的原片不用于测量。请保留每次试验的原目录及其完整文件，不提交个人录像或大文件。
3. 结束后从原片离线识别顶标和灯区，自动生成 top.json。这里 processed_ns 指俯拍端记录原帧的时间，offline_only 为真，角点不可作为当时车上可用的信息。不要把原片按名义帧率重新定时。文件长度、摘要、镜头、试次和曝光顺序均需吻合。
4. [离线入口](witness.py)支持重建和导出原始分辨率的 PNG。下例输出编号 100 到 120 共 21 张，编号从 0 开始并包含端点。可省略 --top 单独看图。若俯拍 Pi 和复算电脑的 OpenCV 版本不同，请在最终复算环境从原片重建 top 日志。配对审计会逐项比对角点，不采信不同环境的近似结果。

```powershell
python -B -m hardware_v3.stop.witness trial/frames --lens trial/lens.json --top trial/replay_top.json --preview trial/check --frames 100 120
```

原片模式下，无论空载或载棋，轮组复核表的 witness 都填原始 raw.y8。带棋时用 [逐次标注模板](../brake_fit/grip.md) 的 --label-template 生成带试次编号、元数据摘要和棋数的 CSV，按录像填写区间。载荷标注仅用于核实各个时段还能推着几枚棋，Y8 灰度帧不能替代红白字实拍训练。同物理限制下的手推滑行仍用 [coast_io](../coast_io/README.md)。两者都存亮度平面，但元数据和试验目的不同，不要交叉重命名。

## 现在就可以复现

从项目根目录执行。依赖 Python 3.10+、NumPy、带 aruco 的 OpenCV、pytest，以及测试前视网络所需的 CPU 版 onnxruntime。Pi 采集另需系统的 Picamera2、libcamera。包内只在显式采集时导入 Pi 接口，输出要求新路径。

```powershell
python -B -m pytest -q -p no:cacheprovider hardware_v3/stop
python -B -m hardware_v3.stop.dryrun --keep scratch_stop --out scratch_stop_summary.json
python -B -m hardware_v3.stop.analysis --body scratch_stop/hand/body.jsonl --log scratch_stop/hand/corners.json --lens scratch_stop/hand/lens.json --settings scratch_stop/hand/settings.json --out scratch_stop/hand/replay.json --pairs scratch_stop/hand/targets.csv
python -B -m hardware_v3.stop.repeat scratch_stop/ideal_fixed/report.json scratch_stop/delayed_brake/report.json --speed-band 295 305 --axis-deg 0 --half-angle-deg 10 --out scratch_stop/group.json
```

[合成报告](synthetic.json)覆盖 15 种情况。理想固定靶注入匀速 300 mm/s，零指令写出后继续 100 ms，再用 400 ms 线性减速。下面的工况没有实车含义。

| 合成工况 | 零指令后最大前进 mm | 所用图像曝光起最大前进 mm | 最小采样间隙 mm |
|---|---:|---:|---:|
| 同钟固定靶 | 90.00 | 120.00 | 186.00 |
| 双机时钟，50 ppm 偏差 | 93.72 | 123.72 | 186.00 |
| 双机、角点噪声 0.13 px、9 帧顶标缺失、11 帧前视序号跳过 | 93.92 | 123.94 | 183.43 |
| 继续匀速时间改成 220 ms | 126.00 | 156.00 | 150.00 |

双机例的时钟及顶摄曝光不确定度上界约 33.92 ms，足以使 300 mm/s 下的时间对齐相差约 10.18 mm。另有接触、横向制动、像素识别、手推和推理迟到回放。连续遮挡、漏发命令、移动地标、固定靶移动和禁驱反馈这五类异常按预期拒绝。手推例的预测人为注入已知 10 mm 偏差，仅检验 1.2 s / 3.0 s 等目标时刻和统计代码。单测另用 25 张合成画面实际调用仓库中的 GroundDetector 与 RivalTracker。没有测量实机推理性能。

## 台架器件和几何

| 项目 | 数量 | 选择及安装 |
|---|---:|---|
| 俯拍基准 | 1 | [Raspberry Pi Global Shutter Camera](https://www.raspberrypi.com/products/raspberry-pi-global-shutter-camera/)，IMX296，全局快门，3.45 µm，最高 1456×1088@60 Hz，1/4″-20 螺纹 |
| 俯拍镜头 | 1 | [CGL 6 mm CS](https://www.raspberrypi.com/products/raspberry-pi-high-quality-camera/)，CS 直接装，按[镜头装配说明](https://pip-assets.raspberrypi.com/categories/659-raspberry-pi-high-quality-camera/documents/RP-008198-DS-1-cs-mount-lens-guide.pdf)调后焦光圈。此为根据卡口与视场选出的候选，需实物验证边角和对焦 |
| 独立俯拍主机 | 1 | Pi 5、原厂成品电源、存储、[Standard–Mini 相机线](https://www.raspberrypi.com/products/camera-cable/)。Pi 5 端为 [22 针接口](https://www.raspberrypi.com/documentation/accessories/camera.html)，购线时核对传感器端。保持车上两路 CSI 可用 |
| 支撑、测量 | 各 1 | 额定承载合适的俯拍架、独立防坠、钢尺、角尺、低反光照明和手控漫射灯。支撑在测试区外，禁止在人上方悬挂试件。两 Pi 通过画面中的同一光区对时，不接 GPIO |
| 车标、手推靶 | 各 1 | [D54 顶标与两种高度的手推靶](../dummy/)，[A4 标记页](markers_A4.svg)。架上和实车分别称重，车标两根支架 PETG 实心估算共 32.54 g，另加板、纸及紧固件。改变载荷需复测 |

光轴垂直、离地 2400 mm、标称焦距 6 mm 时，按像元尺寸估算地面覆盖约 2010×1501 mm，260 mm 顶面约 1792×1339 mm，顶标 50 mm 黑边约 41 px。实际取景以校正后像素为准。保证灯区、地标和两顶标无裁切、无遮挡。实际记录帧率可能低于传感器标称帧率，直接检查帧间隔。

A4 用 100% 原尺寸打印，量 100 mm 校验线、横纵黑边和白边。每块黑边 50 mm，单侧白边约 8.33 mm，图案正向，纸上 +X 朝右。按台架俯视图 X 向右、Y 向下、角度顺时针。地标中心 0、1、2、3、5 依次在 (0,0)、(1500,0)、(1500,1000)、(0,1000)、(750,0) mm。地标 5 独立检查，不能挪到图像方便的位置。车顶 ID4、靶顶 ID6 各自量黑标实际高度、前/右偏移及朝向误差。标称 260 mm，矮靶换成 240 mm。标高混用会造成中心位置随离轴距离变化。顶摄由 [OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) 取亚像素角点，四地标中位中心估计 [solvePnP](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) 外参，各顶标的四角光线在其实际高度求交，逐帧检查地标和实物边长。

## 先量静态误差，再做双机采集

1. 复制 [settings.template.json](settings.template.json)。填唯一的 run_id，固定工况用 setup_id 记录底盘、轮型、电池电压段、载荷、路面、方向、驱动版本和靶高。不同载荷或安装使用不同组。world_from_bench_mm_deg 是台架原点在场地的 x、y 和顺时针角。默认同坐标。使用车端模型时保持一致。记录从头到尾同一标高。
2. 按 [field 内参说明](../field/README.md) 在独立 Pi 标定俯拍镜头。保持相同画幅、裁剪、光圈、对焦与成像模式。移动硬板覆盖边缘和两个方向的倾角，锁紧对焦。每格填实测值。下例用 front 命名这台独立主机的唯一镜头，文件放单独目录。核对 reject 为空。

```bash
python -m hardware_v3.field.record top_board --pi --views front:0 --size 1456 1088 --fps 60 --optics top6 --frames 1800 --save-every 30
python -m hardware_v3.field.calibrate fit top_board front top_K.json --square-mm 22
```

3. 电机电源物理断开。在 [measurement_template.csv](../dummy/measurement_template.csv) 副本用尺测量六个 id4、id6 位置和角度字段，每个姿态用唯一 sample 名，分布在中心、边缘、不同角度。每次都让两靶全程静止。先填 optics，包括经过静止和运动清晰度检查的 max_exposure_us。下例的曝光、增益和矩形仅为命令格式示例，需按实际画面选取。

```bash
python -m hardware_v3.stop.capture --pi --lens top_K.json --run-id X344_L+0 --seconds 3 --gain 2 --exposure-us 900 --out stationary01.json
python -m hardware_v3.stop.static stationary01.json --survey measured.csv --lens top_K.json --settings S.json --out static_report.json
```

static 支持一次传多个角点日志，用每个 run_id 查 sample。按[手测表说明](../dummy/MEASURE.md)填 source=measured、实际场地坐标和顺时针角。measured_tag_mm 与 dummy.height_mm 均填 ID6 实测高度。只做俯拍时 visibility=range_only 且 image 留空，静态误差复核要求两个顶标都在。用卷尺量当天位置，不能把 station_ref 的设计坐标当成测量值。

取每个姿态各帧误差，检查系统偏差。实测静态偏差的最大值不能直接当作全场保证。将独立测量误差、可能的扭转、实际运动模糊、尺寸和安装误差计入 reference_error_mm 与 reference_yaw_error_deg。不掌握参考误差时先停留在静态检验。模板的时间和稳定阈值是初筛参数。按静态速度噪声、图像帧率、回传频率、独立授时精度复核后固定使用。reserve_mm 是实验要比较的边界，不能当成真车制动上限。不具备独立相对边缘速度上界时保留 relative_edge_speed_bound_mm_s 为 null。

4. 双机用 optical。参考相机和车载前视各选一个原始画面的固定小区，可同时看到同一漫射灯的缓慢非周期明暗切换。避开地标、目标及运动路径。锁定曝光和增益。分别从暗亮平台取有间隔的上下门限写入 overhead_levels 与 onboard_levels，俯拍为 Y 亮度，前视为原图通道均值。填实测或经验证的前视整幅滚动读出上界 onboard_readout_bound_ms 及两钟相对漂移上界 rate_error_ppm。不能用标称帧率猜时钟精度。主机不休眠。只有两相机在同一台 Pi 且 boot 标识相同，才可改用 shared_host。
5. 先开俯拍，再开车上前视。听从终端的 START 和 END 提示，在前、后留白段各手动切换灯 3 次，使用明显不同的间隔，各段都让亮度稳定。活动中灯保持不变。禁用激光和频闪。两机同时看不到同一光区时不能拼接日志。用 [libcamera SensorTimestamp](https://github.com/raspberrypi/libcamera/blob/main/src/libcamera/control_ids_core.yaml) 的首行曝光起点与 CLOCK_BOOTTIME 整数纳秒。俯拍采用曝光中点。光变化用上个稳定样本到下个稳定样本的曝光结束加滚动读出界定，以所有时间区间和频漂约束求可行的仿射变换，保留最坏时间不确定度。漏边、倒序、周期歧义、超界和试验时段无两侧支撑均会拒绝。图像缓存按 [Picamera2 YUV420 行跨度](https://github.com/raspberrypi/picamera2/blob/main/picamera2/request.py) 截取。
6. 手推模式的前视须先取得 [field.survey](../field/README.md) 的 front:stock 标定和实测 centers.json。D54 的辅助近摄用于棋子，此处只取主前摄。电机断电，车架固定，按实际场地姿态填 pose。下列两条命令分别在两台 Pi 上执行，先确认真实 ROI、主机接口序号和文件路径。

```bash
python -m hardware_v3.stop.capture --pi --lens top_K.json --run-id H01 --out top.json --seconds 48 --fps 60 --gain 2 --exposure-us 900 --light-roi 120 340 18 18
python -m hardware_v3.stop.hand --pi --motor-power-isolated --lens lenses/front.json --plane plane/front.json --centers centers.json --pose 230 500 0 --run-id H01 --out body.jsonl --gain 2 --exposure-us 1200 --light-roi 210 450 22 22
```

出现 MOVE HAND TARGET ONLY 后按 [手推时间表](../dummy/hand_plan.csv) 操作。车心 (230,500)，观察车和假靶均朝 +X。先用 x=1030、y=260→740→260 做完整横移，后用 x=800 做裁边压力。纵向 x=1150→800→1150。名义高靶的前视近处容易裁顶，低靶可作独立复测。每个动作单独记录，有效段 8.5 s，前后各留 8 s 对时。相机序号、曝光、收帧和追踪完成分别记录，缺测保留空值。静止姿态会与俯拍结果核对。

## 现有控制器只读接入

独立 hand 命令已能采手推数据。若要比较实际策略预测，或分析之后已有的停车日志，用下列回调替代手推脚本。传入现有驱动已经产生的事件，禁止用它启动驱动。一个记录器只接一路有严格序号的前视，融合后也要保留真正的观测时刻。回调须先停再退出上下文。

```python
from hardware_v3.stop.log import Recorder, brightness

with Recorder("body.jsonl", run_id="S01") as log:
    # 下列变量来自各自事件。每类按发生时间调用，可缺省没有发生的事件。
    log.light(sensor_ns, exposure_us, brightness(raw_bgr, roi))
    log.camera(seq, sensor_ns, received_ns, ready_ns, opponent_mm, velocity_mm_s)
    # 每次策略调用返回时记一次，包含未被写出的决策。老程序可暂不记录。
    log.policy(decision_ns, policy_return_ns, frame_seq=used_seq)
    log.forecast(anchor_ns=t102_ns, ready_ns=finished_ns,
                 positions_mm={1.2: (x12, y12), 3.0: (x30, y30)})
    log.tx(sent_ns, frame_bytes, decision_ns, frame_seq=used_seq, brake=first_full_zero)
    log.feedback(received_ns, received_bytes)
    log.segment(start_ns, end_ns)  # 单次完整试验只标一次
```

所有 t 均为同一台主机的 CLOCK_BOOTTIME 纳秒。102 s 是比赛时刻，取该轮决策对应的真实时钟锚点。给定 1.2 s、3.0 s 的**场地绝对中心**毫米坐标，向右、向下为正，目标时刻从锚点起算。没有预测则省略，不用未来帧、旧轨迹续写或假装实时。ready_ns 为结果真正可用时刻。未确认的目标用 None。velocity_mm_s 也可留空。心跳沿用源决策时刻，成功写返回时记 sent_ns。只支持项目 WHEELTEC D/GMR 的 11 字节发送、24 字节回报。没有 MCU 到达时间，反馈仅按主机收帧时刻比较，无法由此单独估计机械打滑。

- hand_dummy 固定本车，电机电源隔离，人手移动无动力软靶。任何非零命令作废。
- open_brake 仅用于已有的独立、受控、空旷区域制动试验记录，完全移除假靶，要求已验证的驱动、独立急停和无人行进区。
- fixed_brake 仅在已独立证明全部停止行程与余量后才分析，静止软靶置于停止包络以外。禁止动力追人手移动的靶，禁止靠碰撞标定。若未具备上述条件，就只开展断电手推和离线复核。

## 读报告和训练标签

```bash
python -m hardware_v3.stop.analysis --body body.jsonl --log top.json --lens top_K.json --settings S.json --out result.json --pairs targets.csv
```

无靶时去掉 --pairs。所有输出 motion_authorized 恒为 false。报告带四份输入的 SHA256。检查以下字段。

- perception 按同一时钟分开曝光、接收、结果准备、决策和写出。缺失请求序号与有帧无确认分别统计。结合真实曝光间隔和包含首尾的有效发布最大间隔检查遮挡与处理超时。只在 frame_seq 指向真实且决策前已完成的图像时计算图像链路。
- braking 用实际时刻的局部线性拟合测速度，取提前窗口速度中位向量为运动轴，比较朝前和朝左的指令、回传与顶摄测量。要求写出前连续运动、持续零帧、足够心跳和末段持续低速小位移。分别从曝光、决策和首个零指令报告最大前进、横漂和稳定时间。90%/50% 持续降速点受采样、平滑和同步影响，不能解释成硬件中断时延。repeat 只汇总同配置、同速度方向分组的独立日志，拒绝重复。最大值和分位数均为已观测样本。
- clearance 逐帧计算实际偏航矩形的欧氏净距，重叠时用分离轴穿入深度的负值。min_sample_mm 使用离散帧和容许缺口内的线性插值。给出独立相对边缘速度上界后，conditional_margin_mm 才从同帧真测最小距离中扣去两车中心误差、各角点因偏航的位移、相对速度上界乘以半个最大共视间隔加时间不确定度、以及保留量。上界需涵盖平移和转动。无依据则保持空值，任何正值均无授权意义。
- opponent 分别给出曝光时、可用时和 0.15/0.3/0.6/1.2/3.0 s 终点误差。matched 只比较同一组锚点上的模型、位置保持和恒速外推，按预测锚点之前已收到的最近有效检测计算，报告缺失、过旧、无速度、输出迟到及超出真值时间窗的数量。单个终点无法代表整条路径。
- CSV 的 obs_* 与 horizon_s 是可用输入。label_x_mm、label_y_mm 是未来位置。label_within_reserve 看整个未来窗口，同时测得的上界已落入保留距离记 1，有独立速度界且整个窗口下界均大于保留距离记 0，其余留空。缺测不填零。audit_*、所有 label_*、时间标识和实验编号都不能当成策略输入。按完整动作、工况和采集批次隔离训练验证，禁止随机拆邻帧。后续实测前保留合成、静态手推与真车分表。

## 指令时钟复核

用[首次发包与保活重发](dispatch.md)检查主机时序。perception 的 decision_to_tx_ms 包含每一次重发，仅说明所有写出时的指令年龄。要判断持续排队，看按原决策时间去重后的首发年龄及策略返回后等待时间。
