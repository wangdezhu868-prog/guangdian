# Mini 294 的航向、侧推与定位误差台架

**先让电机断电。** 本目录读取现有日志，或者在明确指定的独立树莓派 I²C 总线上采集一块外接 IMU。没有下发底盘命令、刷固件、解除失能、切换比赛策略或真机试跑。所有示例结果均为合成数据。场外俯拍和量规只服务于赛外校验，车载估计器从不读它们的角度。

## 最重要的两个区别

**车身转角** 决定能否接住棋。**角度估错多少** 决定把棋记到地图的哪个位置。滤波能修正后者，无法挽回已从边上滑过的棋。车体 +X 朝前、+Y 朝左、+Z 朝上。按前左后右 F/L/B/R 依次绕 Z 正转 90°。每一面沿法向向外为 n，朝它左手方向为 t。场地 x 向右、y 向下，航向顺时针为正。故机械角 `yaw_ccw_deg` 对应 `yaw_cw_deg = base_yaw_cw_deg - yaw_ccw_deg`。角速度统一用 °/s，日志时间统一为 CLOCK_BOOTTIME 整数 ns。

沿用方形半宽 147 mm、棋半径 33.5 mm 的名义尺寸。假定车在整个 420 mm 行程内保持某一固定偏角，仍沿当前车体面法向直移。初始棋心在理想面坐标 (600.5, +145) mm。要同时检查侧向余量和达到接触点所需的纵向行程。

|真实顺时针偏角|420 mm 后的横向偏差|棋心在实际推板切向的坐标|几何结果|
|---:|---:|---:|---|
|0°|0 mm|145.00 mm|距平面末端 2 mm|
|0.5°|3.67 mm|150.23 mm|超出平面 3.23 mm，仍可能擦角|
|3.5°|25.64 mm|181.39 mm|超出板端加棋半径，直走会漏过|

[几何表](geometry.csv) 含另一侧与中心。从投影关系 `t_actual = n sin(δ) + t cos(δ)` 可算出 +145 mm 工位只需约 +0.191° 就越过名义平面边界。若实际连续平直区小于 294 mm，调用 `geometry.transport(..., clear_half=实测半宽)`。这只是理想直线路径。麦轮侧滑、闭环横移、角部圆角、板挠曲和碰撞后的棋子运动还没有建模。不能把“擦角”直接算作丢棋，也不能把旋转投影误差当成真实横移测量。

若车身未偏转，只有地图配准角错了 0.5°，距离车心 1 m 的目标可被错放 8.73 mm。固定车心，仅将 [G11 旧工位](../gap100/cases.csv) 的棋坐标相对方盒旋错 ±0.5°，99 mm 档有 8/48 被读为至少 100 mm，100 mm 档有 24/48 被读为小于 100 mm。[逐档计算](gap100.csv) 不含识别误差。若棋和车框一起共转，同一帧的局部间隙不变。该风险针对不同时间或参考系的棋图、车身与轨迹混用。边界样本应保留测量区间和“不确定”，未改变 G11 的判断。

## 原车可复用什么

先核实用户实物。以下是项目附带源码所示 D 版默认 GMR 示例，与用户实车版本未必相同。可运行 `python -B -m hardware_v3.heading_io.source_check`，只读压缩包并输出原文件摘要与匹配行，不执行原厂程序。

- [D 版 2023.04.21 原始目录](../../1.Mini%20ROS小车附送资料/6.STM32运动底盘源码/适配STM32控制板_D版_2022.05.17-现在/) 的 `HARDWARE/usartx.c` 第 22、53、95–102 行显示，发送周期为 20 Hz，Z 速度用四轮编码器反算。只要 `Flag_Stop=1`，陀螺 Z 字段被强制置零。**不能用这些帧估计陀螺零偏，不要为测量而解除失能。** 已有有效 D 版记录可只读回放，失能记录仍可作为轮速诊断。接收使用 [原协议层](../electronics/chassis_link.py) 的 24 字节校验与解码。
- `HARDWARE/MPU6050/MPU6050.c` 第 48–67、317、472–494 行及 `system.h` 第 99 行显示，内部采样 100 Hz、±500 °/s，开机前约 10 秒会更新零点，之后发出的是已扣除板端零点的值。ROS 2 原包 `humble-src-2023-12-29.zip` 内 `wheeltec_robot.h` 第 65 行的因子为 0.00026644 rad/s 每单位。这里再取负号并换成 °/s，重新估计剩余偏差。板端未提供逐样本采样时间，不能把接收时间叫作传感器采样时间。
- 原车 URM09 每面一只，按 [已有托架](../electronics/README.md) 的 n=145、t=+80 mm。两相反方向声束若都理想命中平行墙，宽度 `W=(d1+d2+290) cos δ + 160 sin δ`。2 m 宽场地偏转 +0.5° 时，回声和仅变约 −1.32 mm，3 m 时也只约 −1.28 mm，远小于原接口厘米粒度。[灵敏度表](sonar.csv) 尚未计入异步采样、宽波束和车体遮挡。保留墙距定位，四个孤立回波不送入亚度航向更新。
- 不新增激光雷达。若后续已有符合竞赛条件且确认可使用的车载扫描器，可把去运动畸变的墙面段送到 `wall.wall_fix`。Q31 副机、触板主机和中央雷达位有空间冲突，见原机械包。地面墙脚线也可由车载相机提取，前提是按地面 z=0 独立标定。棋顶 z=17 mm 的 [Q31 标定网](../gap100_cal/README.md) 不能直接代替地面标定。

## 可单独采数的轻量增购

[物料清单](BOM.csv) 以原主 Pi、独立台架电源和工装已具备为条件。按厂商页面单件标价，[Adafruit 4438](https://www.adafruit.com/product/4438) 为 11.95 美元，裸板 25.6×17.8×4.6 mm、1.7 g。[4397 线](https://www.adafruit.com/product/4397) 为 0.95 美元，长 150 mm。两件合计 12.90 美元，未计税运、绝缘固定件、时间和备件。线材、夹具及整车质量都要实称，未下单。

建议先在无车台架中央刚性固定，实装可试左侧 G10 边条，板中心 (80,+131.5) mm，板底以原顶板 z=140 mm 为安装参考，长边沿 X。名义 PCB 覆盖 x=67.2…92.8、y=122.6…140.4。需再量连接器突出量、走线、相机桥、挡板、螺丝和上方净空，未证明整机无干涉。刚性绝缘、Z 朝上、无软泡棉晃动，线束应力释放，远离轮电机和大电流回路。偏心安装在刚体上不改变角速度，但会叠加切向、向心加速度和板振，所以本程序只在静止段用加速度计检查倾斜。外接板及固定件不能伸出原外廓。

[Pi 针脚说明](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html) 与 [Adafruit 接线说明](https://learn.adafruit.com/lsm6dsox-and-ism330dhc-6-dof-imu/pinouts) 配套核对。断电接线，用主 Pi 已启用的 I²C1，整套台架不接通电机电源，避免给车控反供。板上 QT 口配 4397 线，红接 3.3 V 物理脚 1，黑接 GND 脚 6，蓝 SDA 接 GPIO2 脚 3，黄 SCL 接 GPIO3 脚 5。先核对针序和地址，不能仅凭线色。避免接 5 V 或把 3Vo 输出当成输入。默认地址 0x6A，独占本板，不能与另一驱动同时操作。

参考 [ST DS12814](https://www.st.com/resource/en/datasheet/lsm6dsox.pdf) 第 9.14–9.17、9.29 节及 [AN5272](https://www.st.com/resource/en/application_note/dm00571818-lsm6dsox-alwayson-3d-accelerometer-and-3d-gyroscope-stmicroelectronics.pdf) 的轮询方法。`capture.py` 在显式启用后检查芯片标识 0x6C、空闲 ODR 和默认控制寄存器，设置 BDU、自动递增、104 Hz、±250 °/s、±2 g。两个数据就绪位都有效才从 0x22 连读 12 字节。只写 IMU 的三个配置寄存器，正常退出时恢复空闲。标识相同的其他型号仍不可混用。记录读前和读后时刻，无 FIFO 保证或片内时间戳，漏读由间隔统计发现，不补造样本。I²C 上板尚未实测。

## 先做离线复现

在项目根目录用 CPU 环境。需要 Python 3.10+、NumPy、SciPy、OpenCV 和 pytest。实机采 IMU 才需 smbus2，俯拍沿用 [stop 依赖与流程](../stop/README.md)。以下目录取新的名称，避免覆盖旧数据。

```powershell
python -B -m pytest -q -p no:cacheprovider hardware_v3/heading_io
python -B -m hardware_v3.heading_io.dryrun --out scratch_heading --repeats 12
python -B -m hardware_v3.heading_io.audit fit scratch_heading/external/train/run.json --model scratch_heading/new_model.json
python -B -m hardware_v3.heading_io.audit check scratch_heading/external/mixed/run.json --model scratch_heading/new_model.json --out scratch_heading/new_result
```

13 项 CPU 测试已通过，含原 stop 同机钟与双机光学同步、36 个量规工位、跨 ±180°、检查相机真值不进入估计、失能帧、未来更新、缺帧、中断、错源和重复帧。采集器仅用模拟内存总线测试。回放提供逐帧 trace.csv 和 report.json。`data_quality_reject` 仅检查数据完整性、初始角和参考覆盖，空列表不表示允许控制。所有结果均保持 `auto_drive=false`。

## 实测步骤

1. 按 [heading_jig 说明](../heading_jig/README.md) 量机械零角、固定上裙板与车轴不平行误差。按 [stop](../stop/README.md) 设置 ID4、五个场地基准和俯拍标定，实测顶标中心、标高和角偏置。顶标与车轴非平行需写入 `own.yaw_offset_deg`。量规测量不确定度和俯拍角误差要分别核实。50 mm 黑边标的角分辨率可能不足，0.1° 工位不保证能判正负。
2. 复制 [run.template.json](run.template.json) 至本次目录 `H001/run.json`。按同一套相机和真实刚性安装填写 setup_id、device_id、唯一 run_id、实际起始顺时针角 seed_yaw_cw_deg、最大可接受同步不确定度 max_sync_ms、独立评估的 reference_yaw_error_deg。模板中的 null 必须由实际量测或试验要求替换。face 是此次推行的物理面。校准和留验使用不同 run_id，严禁同一次记录改名充当留验。
3. 首选同一台 Pi 同时记录独立 IMU 和场外俯拍，便于静态台架使用同一启动时钟。复制 [stop 配置模板](../stop/settings.template.json)，源为 pi、run_id 对应、sync.mode 选 shared_host，完善 optics 和几何参数，俯拍曝光上限必须实填。先启动俯拍，在另一终端启动 IMU。下面示例的相机序号、快门、增益和镜头文件需按台架实测替换。IMU 文件的首个有效样本定义本次轨迹起点，俯拍先开始、后结束。

```bash
python -m hardware_v3.stop.capture --pi --camera 0 --lens H001/overhead_lens.json --run-id H-001 --out H001/corners.json --seconds 55 --fps 60 --gain 2 --exposure-us 900
python -m hardware_v3.heading_io.capture --pi-isolated-4438 --out H001/imu.jsonl --run-id H-001 --device-id 4438-A --seconds 40
```

若用不同 Pi，应按 stop 同步灯流程在两侧记录非周期亮度边沿，`body` 指向同一主 Pi 的 [stop.log.Recorder](../stop/log.py) 文件，需含一个有效 segment 和 light 回调。同步模式改 optical，配置原有曝光、亮度阈值及频偏界。复用 ClockMap 求可行时钟映射范围，拒绝无前后支撑的外推。俯拍取曝光中点，保守加上半曝光时间。只有同一启动时钟才能使用 shared_host。驱动使用的 monotonic 秒值、系统 UTC 和计分停表都不能直接当成这里的时间。

若已有校时并独立审核的顶视轨迹，可把 `overhead` 设 null，`reference` 填 [参考模板](reference.template.csv) 格式的相对路径。每行 clock=CLOCK_BOOTTIME、source=pi、boot 为同机 [boot_id()](../stop/log.py)、唯一整数 sample_ns、uncertainty_ns、世界坐标及 yaw_cw_deg，role=reference_only。若读取原车历史反馈，设 `body` 为对应 stop 日志，`imu` 选 stock，实物版本核对后设置 `verified_firmware` 为 GMR_D_20230421。已有日志只读，不需要向车发指令。外接 IMU 路线也可同时读带失能标志的轮速，此时陀螺 Z 不参与计算。

4. 开始静止至少 3 s，取 quiet_s 内角速度中位数和 MAD，对外接板检查重力方向。手动慢转并回摆约 ±10°，持续 15–25 s，两半段均要有加减速与反向，峰值超过 8 °/s，结束后再静置。大幅摆动在开阔台面，**先撤掉贴近车身的量规**。不要使用只有 ±0.1° 的静态记录估计延迟。记录 ID4 丢失、跳动和错误码，重拍被遮挡的校准段。
5. `audit fit H001/run.json --model model.json` 拟合。新建 H002，role 改为 validation，保持安装不变并重新静置归零。每面沿直尺手移，安排空载、接触一枚棋、靠近板端、起停、转回、遮挡和静止保持。按上面的完整命令运行 `audit check`。手移只能检验几何和时序，电机驱动时的轮胎侧滑、带载振动和闭环残差仍没有实验证据。记录变化的载荷与方向，不要混在同一标定里。
6. 若只复核静态量规，可在已有动态模型后单独做。初始使用独立测出的零角，手转到待验工位，保持至少 0.8 s，读取 [faces.csv 示例](../heading_jig/example/out/faces.csv) 同格式的实测输出，每面每次新 run_id。下面命令用量规时刻之前的 IMU 结果比较，实际记录的 source 应为 measured。若量规时钟为空，只有独立记录了对应静置时刻才可追加 `--manual-ns 整数纳秒`。量规结果不进入滤波器。

```bash
python -m hardware_v3.heading_io.jig H002/run.json model.json faces.csv jig_H002.json
```

## 估计器、输入边界与证据

时延拟合采用 [SciPy robust least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)，对 300 ms 间隔内的陀螺积分与光学角度差做 soft_l1 拟合，限制比例与 0–150 ms 有效读出延迟。分别拟合前后半段，检查激励、尺度、延时一致性和残差。滑动窗口相关，半段差异只能诊断稳定性。拟合量混合了传感器滤波、异步读出、接口排队和时间映射误差，无法分解为硬件内部采样时间。sample_est_ns 是估计的样本时刻，ready_ns 是原始读出时刻。报告的读出误差未包含下游推理和执行延时。

使用 [OpenCV KalmanFilter](https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html) 的二维状态，即顺时针角与残余角速度偏置。输入是去初始偏置后的陀螺角增量，状态转移矩阵第一行为 `[1,-dt]`。参考 [ROS robot_localization 的滞后数据处理](https://docs.ros.org/en/noetic/api/robot_localization/html/state_estimation_nodes.html) 回到测量时刻更新，再重算至最新已收到的 IMU 样本。输出历史不回写。墙线更新超过 250 ms、重复、顺序异常或创新超过 3.5 个标准差均拒绝。角速度数据中断超过 2.6 个标称周期，结束该段并要求重新对准。协方差参数是调试先验，不能公开当作实测误差上限。

墙线输入可选。只有已在车上验证属于同一条与场地轴平行的墙、具有真实采样时间和输出时间的片段，才可调用 `wall.wall_fix`。使用 [OpenCV fitLine](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html) 的 Huber 距离，至少 16 点，支撑长度至少 450 mm，检查拟合残差、两半一致性和棋盘轴歧义。禁止使用赛外俯拍、机械测角、其他车或棋群充当绝对角度。手填标签不能证明来源，原始墙段与外参须留档。此包未实现自动墙体分割。没有可靠墙线就让 fixes 为 null。

```python
from hardware_v3.heading_io import wall
fix = wall.wall_fix(meta, sample_ns=t_mid, ready_ns=t_available,
    xy_forward_left_mm=deskewed_points, heading_seed_cw_deg=last_heading,
    origin="onboard_wall_line", sigma_floor_deg=measured_floor,
    orthogonal_wall_confirmed=True)
```

按 [墙线模板](fixes.template.csv) 保存，按 ready_ns 递增，重复观测不能再赋新时间。meta 沿用同一车载日志头。可用 origin 为 onboard_wall_line 或 onboard_lidar_lines。时间偏差、墙不直及基准误差必须进入不确定度。原车轮速和 IMU 是不同信息，但侧滑时轮速反算偏航会偏，作为单独的比较曲线，不让轮速强行压住陀螺。轮速曲线以接收时刻对齐，报告不把差异全归因于打滑。

## 合成复核

[完整报告](synthetic.json) 与 [24 条压力记录](stress.csv)。每种采样配置一条双向激励数据拟合，另外 12 个噪声种子验证。每次 30 s，真实转角波形相同，外加 0.24 °/s 固定偏置和逐渐增至 0.16 °/s 的漂移。可选墙线每 0.5 s 一次，通常滞后 94 ms，混入 370 ms 延迟和 8.5° 偏角。墙点来自已知几何，未验证能从实战图像稳定分割。表中为每次角度绝对误差 P95 后再跨种子取中位数，单位 °。

|合成通道|设定延迟与估计 ms|始终取初始朝向|只积分陀螺|有车载墙角更新|同一结果对读出时刻|
|---|---|---:|---:|---:|---:|
|104 Hz 外接|13.50 → 13.41|1.618|2.939|0.115|0.117|
|20 Hz 原车|29.00 → 28.83|1.618|2.805|0.112|0.129|

给定比例 1.019，两路分别拟合到 1.01915 和 1.02486。固定复核种子中两路均接受 42 个更新、拒绝 7 个超时和 5 个异常值。外接通道的融合误差 P95 在模拟墙线连续缺失 18 s 时升至 1.237°，完全无墙线时为 2.743°。参考缺帧和 IMU 中断各自触发拒用，失能 Z 帧不会被当成静止零偏。故应先实测绝对航向信息能否在侧推时持续获得，再决定是否启用回正控制。没有实际墙角支撑时，先保留原车姿态基线和独立诊断。
