# D06 从摆位到复核

[制作与装配](README.md) · [静态站位](stations.csv) · [手推路线](hand_plan.csv) · [双摄标定](../field/D54.md) · [俯拍与制动测量](../stop/)

以下测量工具只处理本地 CSV、图像和日志。先保留原始记录，用新文件名输出。样例路径均从项目根目录开始。本文中的几何坐标、试验节拍和仿真数据不构成安全距离。

## 单点实拍

1. 用独立直尺或经复核的地面坐标测两车中心和方位。把 [measurement_template.csv](measurement_template.csv) 复制到自己的数据文件夹，**删除未采的行**。保留表头。每次实测用唯一的 sample，多次摆放同一站需不同编号。station_ref 是计划点，不能当实测坐标。若同时采俯拍日志，run_id 同 sample，用 [stop.static](../stop/static.py) 对比独立测量与顶视相机重建结果。
2. source 填 measured。id4 与 id6 的 x、y 是俯视 X 右 Y 下的毫米值，cw_deg 是相对 +X 的顺时针角。own / dummy 的 depth_mm、width_mm 分别填沿各自 +X 的实际外廓深度和横宽。measured_tag_mm 填假靶纸标顶面实测高度，surface 如 matte_white、matte_dark、skin。运行中不要把 L297 等外廓填成 294。
3. image 填相对 CSV 的**前主摄已去畸变全幅图**，保留标定尺寸。真实完整、裁边或空场由人观察，分别填 visibility 为 full、clipped 或 absent。absent 的 ID6 位姿留空。若仅测距，visibility 填 range_only，image 留空。遮住中心、手干扰或无法定性时，保留在单独异常清单，不猜标。需要评估空场误收时不能删掉空场图。
4. 先检查 [D54](../near/README.md) 的前主摄和近摄枚举。前主摄跟踪对手，近摄只查贴板棋带。空场与换纸前后可放同一组棋检查遮挡，不能拿近摄未发布对手坐标作为失败。原 B06 前沿标测量地面点时先移走假靶，占位相同。假靶面板下缘 z=3，并非地面点 z=0。网络目标是虚拟车心的地面投影，不能把面板中点或框中心当车心。

```powershell
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $py -m hardware_v3.dummy.measure measured.csv static_out --returns returns.csv
& $py -m rival_vision.capture_eval static_out/labels.csv plane centers.json static_out/front_eval.json
```

没有测距数据时去掉 --returns 和其路径。只有测距没有图片时跳过第二行评估。输出 static.json 含两车矩形最短距离和回波记录，labels.csv 仅包含有图像的行。坐标转换沿用 [capture_eval](../../rival_vision/capture_eval.py) 的前、左定义。中心误差、空场误收、截边误收应分开汇报。观察中未出现检测框或新位置时按缺失记录，不填上次测量。

## 超声与扫描测距

[range_template.csv](range_template.csv) 每行是一条**静止、同期**测量，sample 必须能在 measured.csv 找到。移动目标的不同步回波不能混入。sensor 取 sonar 或 lidar。origin_forward_mm、origin_left_mm、origin_z_mm 为测距原点相对本车的前、左、高，beam_left_deg 为水平射线相对车头向左为正。range_mm 填毫米。status 为 return 时需正值。missing 或 masked 时保持空白。未收到回波不等于无限远。

- 本车前 [SEN0304](https://wiki.dfrobot.com/sen0304/) 的候选声面中心为 (145,80,157.4)，位置须实测。厂家给出 2 至 500 cm 范围、1 cm 分辨率和 60° 方向角。对正且中轴落在靶内时，原 294 车的声面理想距离比板面间隙多 2 mm。车心差 394，间隙 100，理想轴距为 102。不要拿 2 mm 的差异评判厘米级设备好坏。四路轮询的时序见 [电子包](../electronics/README.md)。侧移时可能先收到墙面、桌面或斜面回波。
- 本项目未确认实装二维激光雷达。stations.csv 的 optional_ray_mm 仅假设 (0,−6,177) 处有一条沿 +X 的可用射线。实际要测扫描高度、原点、角度、最小量程和遮挡掩码。本车新增拱架在该名义原点形成四个角区，左正约为 −175.6…−169.4、−10.6…−4.4、13.0…19.2、160.8…167.0°，与原有遮挡可能重合。中间空间与主机、测距设备布局还须核实。打到本车、支架或线束的束标 masked，不套靶距公式。
- [measure.py](measure.py) 在假车坐标内计算水平射线与矩形立面首次交点，允许车与靶分别有偏航。仅支持射线高度 3…210 mm 内的连续平面，不支持倾斜扫描、穿窗、软面变形。多束扫描可逐束填写。report 中的 residual 为实测减理想轴距，正数表示读远。分别保留对轴缺测、离轴有回波、遮挡和绝对误差 P95。超声是宽波束，离轴回波不直接判假阳性。
- 先用哑光白板，再用暗纸和 [外观纸](output/pdf/dummy_A4.pdf) 第 6、7 页，对照斜入射和环境光。两半按正视拼接，贴平，可用整面无缝纸做基准。厚度影响量距时重新量尺寸。浅色和深色不等于已知反射率。厂家资料也会区分不同反射目标，例如 [HOKUYO UST-10LX 规格](https://www.hokuyo-aut.jp/dl/UST-10LX_Specification.pdf#page=3)。这只是材料影响的例证，不是本车采购或精度依据。单束距离不能代替 SensorLoop.radar 要求的场地绝对坐标。

## 手推折返和时序

固定本车、物理隔离驱动后，用 [stop.hand](../stop/hand.py) 记录主摄跟踪，用 [stop.capture](../stop/capture.py) 记录固定顶视相机。复制 [设置模板](../stop/settings.template.json)，量出本次光学、时钟和误差参数。顶标高度、板厚、表面、遮挡和载荷变化均分开记录。俯视图和本车用同一世界坐标时 world_from_bench_mm_deg 取 [0,0,0]。若另用场地坐标，则设置实际刚体变换。相机在不同设备上时按 stop 的光学对时流程记录，不用文件修改时间或两端各自首次到帧时间配对。

```powershell
& $py -m hardware_v3.stop.analysis --body body.jsonl --log corners.json --lens overhead.json --settings settings.json --out timing.json
& $py -m hardware_v3.dummy.hand approach --body body.jsonl --log corners.json --lens overhead.json --settings settings.json --out approach.json
```

第二条的路线名也可用 lateral、lateral_full。它会首先调用 stop.analysis.replay，拒绝非 hand_dummy 记录以及运动命令。用真实采样点算横向偏离 P95、偏航、首尾位置和最远端偏差。沿规划出程方向投影，以距最远采样点两倍位置误差以内的首尾时刻、相邻采样和时钟界组成折返候选区间。仅在区间之后寻找首个沿出程方向负速度估计，报告实际可用时刻减该区间的范围。它是**首个反向符号**，会受噪声和停顿影响，不能证明稳定跟踪、预测正确或刹车已执行。没有明确返程、没有速度或只有过期帧时保持未决。另看 timing.json 的有效发布数、曝光到推理可用时间和预测误差。A/B/C 三条路线应单独跑，不共用轨迹状态。手工偏离路线时按实测偏差解释，不能强行标成标准动作。

## 刹停距离的实测边界

先完成独立急停、失能、失联及工作区隔离验证。空跑阶段撤走 ID 6、假靶、纸尺和导向条，模式为 open_brake。由已验证的独立控制系统执行，测量程序只读取日志。按速度、方向、轮胎、路面、负载、电池和算法配置分组，不混用不同配置的最优记录。

1. 复核 [stop.analysis](../stop/analysis.py) 的 from_sensor、from_decision、from_tx 三个起点。from_tx 只表示零速帧写出后的运动量，不含之前的感知和排队。比较到停稳前的最大前进与最大横移，不能只看最后位置。没有可关联帧、时钟误差过大、间隔超限或未停稳时，不用该段推断停车空间。
2. 用 [stop.repeat](../stop/repeat.py) 复核同一方向和速度分组的重复结果。为防连续样本间错过最小距离，参照 [stop.geometry](../stop/geometry.py) 的条件余量算法。参考误差和最大相对边缘速度若未可靠限定，就没有可证明的最小余量。观测到的最大停止行程同样不保证覆盖下一次。
3. 只有独立确认场地能够容纳接近前行程、停稳前最坏闭合、测量与重复性误差、侧偏和额外越程，并具备独立断能和无人隔离条件后，才考虑固定靶 fixed_brake。撤走人员，固定假靶，不做对冲或碰撞。若 1.5 m 参考区不足，扩大独立安全场地并重标定，不缩短预留空间。固定靶若移动，该次不得按固定条件处理。测试期间不向车上回传俯视数据。

## 本地校验

```powershell
& $py -m hardware_v3.dummy.stations
& $py -m pytest -q -p no:cacheprovider hardware_v3/dummy/test_dummy.py
```

stations 会重建模板，只填副本。八项专项测试覆盖实体尺寸与切料、手推路径、解码边缘、偏航与测距、capture_eval 标签读入、两种标高反投影、手推日志与未决折返。测试使用理想框和合成日志，没有接相机、串口、车或 GPU。切料、STEP、STL、PDF 和图像的复现用 [bench 的 CAD 依赖](../bench/requirements.txt)，另需 Windows 黑体、微软雅黑或 DUMMY_CJK、GD_CJK_FONT、GD_CJK_BOLD 指向对应字体。切换到该 Python 环境后，从项目根目录执行以下命令。

```powershell
python hardware_v3/dummy/build.py
python hardware_v3/dummy/sheets.py
python hardware_v3/dummy/overview.py
```

三种 STL 已按 0.2 mm 取截面并核验水密和单体，STEP 回读后核对外廓。程序用设计值复核几何，未实测泡沫板翘曲、打印变形、传感回波、响应或制动。
