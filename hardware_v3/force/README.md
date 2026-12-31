# 棋子推阻与接触台架

用于[配套工装](../contact/README.md)的独立台架。只允许手动缓慢施力，动力系统断开。固定压板测接触，手推滑台用相机确认**被推棋子本身**的位移。传感器、标志和俯视相机只用于实验。程序没有电机接口。本次仅做合成与模拟驱动验证，未接入真机。

**先看限值。** 5 kg 是称重元件规格。首件夹具人为试验停止上限 5 N，默认只标到 3.923 N，正式试推建议低于 2.9 N。禁止用电机撞击、堵转、敲击或用手压到止挡。止挡名义间隙 0.5 mm 需实测，碰止挡、线束旁路受力、底座松脱、砝码偏斜或读数异常立即卸载，整段作废。采集时每约 250 ms 显示估计力，达标定跨度 75% 提示卸载，超量程或明显反向终止采样。软件读数有滞后且不能限力，先用已知小载荷练习。

## 在电脑上复现

项目根目录使用 Python 3.10+、NumPy、带 ArUcoDetector 的 OpenCV 和 pytest。输出路径须为新路径。这组命令没有硬件访问。

```powershell
python -m pytest -q -p no:cacheprovider hardware_v3/force
python -m hardware_v3.force.dryrun --keep sled_sim --out sled_summary.json
python -m hardware_v3.force.analysis fit sled_sim --out fit_again.json
python -m hardware_v3.force.analysis score sled_sim --cal fit_again.json --lens-model sled_sim/lens.json --out replay.json
```

[合成报告](synthetic.json)中，240 条 ADC 记录和 60 张真实经 OpenCV 解码的合成 PNG，在 60 个重叠时间窗给出推进 15、受阻候选 10、低负载 8、仅接触 9 和未知 18。故意挡住一帧棋标，缺测窗口取消推进判定。80 Hz、时差 5 ms、0.64 N 均为注入量，**不能当作实物精度、采样率或分类成功率**。测试还覆盖负斜率、时序错误、饱和、零漂、回差、遮挡、移动参照标和透视变形。

## 接线及实物复核

按 [BOM.csv](BOM.csv) 和机械包合并去重。沿用同一台树莓派的 I²C 和 CSI，无需另加 MCU 或对时线。桌面独立供电，断电接线，先核对针号、线序及有无短路。

|端点|另一端|
|---|---|
|Pi 物理 1、6|Qwiic 3V3、GND|
|Pi 物理 3、5|Qwiic SDA、SCL，对应 GPIO2、GPIO3|
|TAL220B 红、黑|SEN-15242 的 RED / E+、BLK / E−|
|TAL220B 绿、白|GRN / A+、WHT / A−|

仅针对 [SparkFun SEN-14729](https://www.sparkfun.com/load-cell-5kg-straight-bar-tal220b.html) 的配色与 [SEN-15242 原理图](https://cdn.sparkfun.com/assets/6/a/5/9/d/Qwiic_Scale.pdf)，换批次先核对铭牌与端子。请查 [TAL220B 数据表](https://cdn.sparkfun.com/assets/e/5/f/5/6/TAL220B.pdf) 的 3–10 V 激励范围。不要替换为长 80 mm 的 TAL220。桥端由采集板供电，不要向桥端另灌电压，Pi GPIO 不接 5 V。参照 [Pi GPIO 与供电](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html) 和 [Qwiic Scale](https://www.sparkfun.com/sparkfun-qwiic-scale-nau7802.html)。单板地址 0x2A，避免同总线地址冲突。

C01 的 40×30×16 mm 为拟留安装空间。装前实测板端子、底面焊脚、弯线净空，两侧各预留 15 mm。板下加绝缘片，用两根扎带固定。模拟线远离数字线，固定在线缆离开传感器的固定端，给滑台留松弛，保证自由端只由推面传力。断电夹好电压表绝缘夹，接桥后启动。程序设置 LDO 目标 3.3 V，要求实测 E+ 相对 E− 为 3.0–3.4 V。压降过大请停机排查。上述范围是本台架检查值。

## 第一次实测

树莓派系统通过 `sudo raspi-config` 开启 I²C，在可见系统 Picamera2 的虚拟环境安装 [SparkFun Python 驱动](https://github.com/sparkfun/Qwiic_NAU7802_Py)。确认 `cv2.aruco.ArucoDetector` 可用。下面以手推模式为例。采集只在显式指定 `--pi` 时访问设备。

```bash
python -m pip install sparkfun-qwiic-nau7802
python -m hardware_v3.force.capture calibrate cal_s1 --pi --fixture S1 --mode hand_sled
python -m hardware_v3.force.analysis fit cal_s1 --out S1.json
```

1. 依照 [竖放模型](../contact/calibration.step) 使用 C04、C05。确保受力中心与实际感受面一致，压缩为正。装空托盘，预热至零点稳定，按提示逐档手动加减砝码并在稳定后按回车。每档预留 0.65 s 后记录 1.5 s。砝码居中，总宽 ≤36 mm，防倾倒。
2. 托盘留在原位。上行 0、50、100、200、400 g 拟合斜率与截距，回程 300、200、100、50、0 g 校验，300 g 用 100+200 g。按[标准重力](https://www.bipm.org/en/committees/cg/cgpm/3-1901/resolution-2) 9.80665 m/s² 换算，未修正当地重力和装夹误差。斜率正负均可，拟合响应必须单调，90% 读数宽度 ≤跨度 1.5%，上行残差 ≤2%，回程 ≤2.5%。漂移或回差大先查摩擦、预紧、旁路及稳定时间。
3. 放回水平安装后重新取零。用独立参考推力计沿实际力线复核水平受力，建议至少 0.5、1、2 N 各往返三次，另做偏心试推。未经水平复核前只用于相对比较。更换机械栈、通道、模式或力线都要重标，更换 `--fixture` 标识。程序要求采前采后均卸载并检查零漂。手动确认全程未碰止挡才能输入 `CLEAR`。

## 固定俯拍和手推

[markers_A4.svg](markers_A4.svg) 用 A4 原尺寸打印，复测 100 mm 线，沿灰线剪下，保留白边。按 [marker_trial.step](../contact/marker_trial.step) 放置。俯视 +X 向右、+Y 向下，单位 mm。固定 0=(0,0)、1=(300,0)、2=(300,200)、3=(0,200)，5=(150,0) 单独交叉核验。固定标黑方 24 mm、带白边 32 mm，用 5 个 C06。ID4 黑方 15 mm、总宽 20 mm，贴在被推棋子顶面正中。六面实际共面，目标轨迹建议从 (60,100) 到 (220,100)。不要把 ID4 贴在推板上。

同一台 Pi 用单路固定俯拍，镜头覆盖所有标和白边，最小黑边实拍至少 22 px。按 [field 内参教程](../field/README.md) 采多姿态棋盘，全部试次保持同摄像头、保护片、分辨率、裁剪及焦点。下例 1.5 屈光度仅示意，固定焦点镜头省略两处 `--lens`。相机名 front 仅复用采集协议。10 秒目标 200 帧，按未压缩 BGR 估算约 553 MB，留足写盘带宽。

```bash
python -m hardware_v3.field.record top_cal --pi --views front:0 --optics topA --size 1280 720 --lens 1.5
python -m hardware_v3.field.calibrate fit top_cal front topA.json
python -m hardware_v3.force.capture run push01 --pi --fixture S1 --mode hand_sled --cal S1.json --camera 0 --optics topA --size 1280 720 --lens 1.5 --seconds 10
python -m hardware_v3.field.session push01/camera
python -m hardware_v3.force.analysis score push01 --cal S1.json --lens-model topA.json --out push01_result.json
```

取下固定螺钉并按 [手推结构](../contact/hand_sled.step) 装滑片。先空载一段，看到 `Manual run now` 再缓慢向 +X 推动滑台后部，保持手指在标记之外，最后卸力。另做[固定止挡](../contact/fixed_stop.step)时，独立重标并采用下列命令。只能用手缓慢压紧，禁止动力。

```bash
python -m hardware_v3.force.capture calibrate cal_f1 --pi --fixture F1 --mode fixed_stop
python -m hardware_v3.force.analysis fit cal_f1 --out F1.json
python -m hardware_v3.force.capture run press01 --pi --fixture F1 --mode fixed_stop --cal F1.json
python -m hardware_v3.force.analysis score press01 --cal F1.json --out press01_result.json
```

## 读数解释与时间边界

[驱动初始化](https://github.com/sparkfun/Qwiic_NAU7802_Py/blob/main/qwiic_nau7802.py)执行模拟前端校准。程序回读寄存器，按 [NAU7802 数据表](https://cdn.sparkfun.com/assets/learn_tutorials/8/8/0/NAU7802_Data_Sheet_V1.7.pdf) 使用通道一、128 倍、80 SPS、有符号 24 位。原始行依次为最后一次未就绪轮询起始、首次就绪读回、数据读取完成、码值。前三列为同机 CLOCK_BOOTTIME 纳秒。未见低电平写 null。相机取 [libcamera SensorTimestamp](https://github.com/raspberrypi/libcamera/blob/main/src/libcamera/control_ids_core.yaml) 首行曝光时刻。每帧只取此前 350 ms 的样本，默认以首次就绪为准。就绪轮询区间或读出耗时超过 5 ms、力采样缺口超过 26 ms 或有效覆盖短于 300 ms 均弃判。检查报告中的时距、估计缺采与龄期，龄期不包含 ADC 数字滤波和滚动快门偏差。仅有独立同事件延迟标定时才用 `--lag-ms` 离线回移 ADC 时间，默认 0。

去畸变后逐帧用 [OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) 检测六标，四角标心定单应，检查 ID5 偏差 ≤2 mm、各边偏差 ≤15%。图像缺失、标志异常、复制龄期 ≥300 ms 不补帧。连续至少 6 帧、跨度 ≥290 ms、相邻 ≤85 ms 才判运动。视觉证据不足可保留接触。

|报告状态|解释|
|---|---|
|no_load|整窗绝对力低于检测底限，弱接触可能漏检|
|contact_only|持续加载，固定台架或运动证据不足|
|pushing|持续加载且棋子前进 ≥8 mm，单步倒退 ≤2 mm，横摆 ≤10 mm|
|blocked_candidate|持续加载且棋子两个方向极差均 ≤2.5 mm，手动停推也可能触发|
|unknown|时序、窗口或载荷过渡不足以判定|

检测底限取 0.03 N、两倍零漂、两倍空载 90% 宽度、两倍回程最大误差和标定最差 90% 宽度的最大值。持续加载要求力 P10 高于底限 1.5 倍。这些是待验证的工程阈值。用空推、单棋、成片棋和人工轻抵四组，各换棋型、桌面和方向重复取样，按整次试验留出验证。窗口互相重叠，不可当作独立重复。报告反映目标棋的位移和整块推面的合力，无法从中推断每枚棋子的受力或电机堵转。
