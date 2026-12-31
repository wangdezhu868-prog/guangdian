# 停表后棋子会滑多远

这是赛外手推台架的记录和拟合程序。**目前只有合成验证，没有真实摩擦系数、碰撞参数或实战得分数据**。全程电机供电物理隔离。俯拍架、ID 标记及其坐标都不进入比赛。脚本不会改动比赛模型、下发动作或连接底盘。

<!-- full-project-start -->
单独转给没有项目代码的电脑时，用 [coast_cpu.zip](coast_cpu.zip)。解压后先看包内 README.md，已有依赖时运行 `python -I -B verify.py`。包内包含静态场地 XML、台架脚本、印刷模板和验证报告。第三方轮子需另备。完整项目可用 `python -B -m hardware_v3.coast_io.build_cpu --out new_cpu.zip` 重新导出，详见[独立环境复核](cpu_verified.json)。
<!-- full-project-end -->

## 先看一条能复核的结论

[合成报告](synthetic.json)包含 23 条轨迹。以 free0 为例，推板停住时第一枚棋的速度为 515 mm/s。生成器使用连续匀减速度、平面点碰撞，地面减速度为 0.28 g，碰撞法向相对速度恢复比为 0.46。这里的输入全是明示的测试数。程序只读相机事件，未把生成器的速度、碰撞或滑动参数交给回放器。

- 六条空滑拟合的连续减速度与 g 之比为 0.27975…0.28066。使用原始场地 MJCF 在 CPU 上回放，按终点误差中位数选择的地面参数为 0.27，按整条轨迹重抽样的候选值 2.5%…97.5% 分位为 0.27…0.28。连续估值与离散引擎最优值存在差异。
- 另用四条碰撞轨迹试验接触参数。保持时间常数 0.012 秒，只对参与碰撞的棋和东墙改沙盒内存中的阻尼比。搜索范围 0.25…1.15，步长 0.05，选择 0.40。该探索是发现地面参数修不好墙碰后追加的，公开验证组参与过研究方向选择。样本少且合成，无法作严格的一次性盲测。
- 13 条验证轨迹中，近距离双棋和极慢轨迹各一条无法获得独立的四帧离板窗口，均保留在 excluded_missing_window。其余每条取各枚棋的终点欧氏误差最大值，再按轨迹取中位数。双棋与撞墙各有一条根本没有撞到，已单列。

|留出工况|轨迹数|原参数 mm|仅改地面 mm|再试阻尼比 mm|
|---|---:|---:|---:|---:|
|自由滑行|4|7.93|0.78|0.78|
|双棋确有响应|3|11.13|6.39|6.14|
|撞墙确有响应|2|8.51|8.51|1.30|
|摆了第二枚，未撞|1|7.93|0.69|0.69|
|放了墙，未撞|1|5.72|0.43|0.43|

墙碰的 33 个可区分压线位置中，判断错误从 4 到 4 再到 0。另有 15 个处于测量不确定带。它们都来自同两次滑行，不能当成 48 次独立试验。加阻尼试验使双棋最大误差由 7.36 升至 10.27 mm。实测前保留原参数。验证中 raster 一条通过 121 张合成灰度图实际解码 ArUco，末位误差约 0.64 mm。其余直接向角点加入 0.045 px 标准差噪声。大于现有车限速的注入速度只用来覆盖碰撞分支，不作为台架操作要求。

## 无设备复现

项目根目录执行。需要原项目 Python、NumPy、SciPy、带 ArUco 的 OpenCV、CPU MuJoCo。这里直接导入 win_lab 的 MJCF 工厂，未实例化 DeviceBatch、未启动 Warp。所有输出都用新路径。

```bash
python -B -m pytest -q -p no:cacheprovider hardware_v3/coast_io
python -B -m hardware_v3.coast_io.dryrun --out trial.json --keep trial
python -B -m hardware_v3.coast_io.analysis trial/raster/corners.json --lens trial/raster/lens.json --settings trial/raster/setup.json --out trial/replayed.json
python -B -m hardware_v3.coast_io.transfer fit trial/fit0/metrics.json trial/fit1/metrics.json trial/fit2/metrics.json trial/fit3/metrics.json trial/fit4/metrics.json trial/fit5/metrics.json --out floor.json
python -B -m hardware_v3.coast_io.transfer contacts trial/bump0/metrics.json trial/bump1/metrics.json trial/bump2/metrics.json trial/bump3/metrics.json --model floor.json --out probe.json
python -B -m hardware_v3.coast_io.transfer verify trial/free0/metrics.json trial/free1/metrics.json trial/free2/metrics.json trial/wall/metrics.json trial/wall2/metrics.json trial/no_hit/metrics.json trial/pair/metrics.json trial/glancing/metrics.json trial/no_pair_hit/metrics.json trial/short/metrics.json trial/too_slow/metrics.json trial/gap_one/metrics.json trial/raster/metrics.json --model probe.json --out verification.json
```

只检验地面时可直接给 verify 传 floor.json。保存报告有每条轨迹的首四帧估速、最终位移、各条虚拟边线、求解器版本、模型源码摘要及参数损失曲线。reference 的 5 ms 离散滑行已与原 MJCF 的 CPU Euler 步逐项核对。

## 实拍安装与采集

沿用[终停夹具](../coast/)、[试验矩阵](../coast/matrix.csv)和[顶摄套件](../stop/README.md)。若有 stop 俯拍装置无需另买相机。推荐一套独立 Pi 5、[官方全局快门 IMX296](https://www.raspberrypi.com/products/raspberry-pi-global-shutter-camera/)、[6 mm CS 镜头候选](https://www.raspberrypi.com/products/raspberry-pi-high-quality-camera/)、适配相机线、成品电源、稳定存储、漫射照明和固定支架。安装高度先参考 2.1 m，用实际画面确认全五地标、边缘畸变与清晰度。机械支撑要独立防坠，操作区避免悬挂重物。全局快门可消除逐行读出造成的位置差，短曝光下仍需检查运动模糊。

1. 用[原地标页](../stop/markers_A4.svg)放 0、1、2、3、5，地标中心为 (0,0)、(1500,0)、(1500,1000)、(0,1000)、(750,0)，ID5 独立检验。+X 向右，+Y 向下。用[棋面纸标](../coast/disc_A4.svg)给第一枚贴 4，第二枚贴 7，黑边 32 mm。ID6 固定在手推架，黑边 50 mm，相对架心前 4、向右 −161 mm。实测各标的黑边、离地高度、偏心、贴纸前后质量和外径。棋顶约 17 mm，滑鞋标约 6 mm。不能把棋标直接按地面投影。贴标遮住了棋字，同轮 D54 的颜色和种类无效。
2. 按 [field 内参标定](../field/README.md) 覆盖各角及不同倾角。下例 22 mm 是示例方格边长。固定对焦、光圈、防护板、裁切和机位。静置棋心于多个用尺测量的已知点，重复放置、旋转，检查 ID6 对前板中点及左右实际触点的反算。用保守测量值填写 [settings.template.json](settings.template.json) 的副本 setup.json。pose_bound_mm 应覆盖棋心位置、偏心、前板朝角投影误差；line_bound_mm 计入画线、棋半径和墙位误差；rest_jitter_mm 为静止轨迹相对中位中心的允许抖动。max_exposure_us 用能可靠识别运动角点的实测上限。不能从合成模板照搬数值。
3. run_id 每次唯一，setup_id 表示同一固定台架、贴标和采集配置，surface 区分实际地板及方向，piece_id 记棋子组合。手推前划好 split，训练用 fit，留出用 holdout。按日期、棋子和重复批次独立划分，同一次手推不得拆成两组。mode 用 free、wall 或 pair。仅 wall 填 plane.wall_x_mm 为实测内表面坐标，其余填 null。实际半径和板前缘填 plane。确认拍摄区没有其它碰撞体或堆叠，双棋试验第二枚静止。
4. 在独立 Pi 上按台架说明开始。每帧只存 Y 平面与原时间，迟后解码。1456×1088、60 Hz 约 95 MB/s，6 秒约 570 MB，建议先实测落盘速度和丢帧。每次从静止开始、沿导向架手推至停、保持到棋静止后至少半秒再动。计入手推前后各约一秒静止余量。不能为了增加碰撞样本猛撞。低速未达墙的轨迹单独记录。手伸入、运动模糊、架体回弹、棋子堆叠、标签翘边或移动镜头时废弃该条。

```bash
python -m hardware_v3.field.record top_board --pi --views front:0 --size 1456 1088 --fps 60 --optics top6 --frames 1800 --save-every 30
python -m hardware_v3.field.calibrate fit top_board front top_K.json --square-mm 22
python -m hardware_v3.coast_io.capture take shot1 --pi --isolated --run-id A01 --lens top_K.json --gain 2 --exposure-us 500 --seconds 6
python -m hardware_v3.coast_io.capture decode shot1 --lens top_K.json --out corners.json
python -m hardware_v3.coast_io.analysis corners.json --lens top_K.json --settings setup.json --out metrics.json
```

Pi 仅采集时需要 Picamera2 与 libcamera。增益和曝光是格式示例。先留存 shot1/raw.y8、metadata.json、镜头文件、setup.json 和试验矩阵，可搬至主机离线处理。decode 校验文件长度、摘要和相机内参，专门支持 ID7，旧 stop.capture 会过滤 ID7。通过 [OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) 解码，复用 [stop.overhead](../stop/overhead.py) 以指定标高反投影。

## 判读与拒用

- 时钟保留同机 CLOCK_BOOTTIME，sample_ns 为首行曝光时刻加半曝光。只用同时可见五地标、架体与所需棋标的时刻。整体可用率低于 85%、最大间隔超过 36 ms、中位间隔超过 25.1 ms、时间倒退、超出高度和标边容差等均拒用。单帧丢失保留原间隔，不补帧。检查 quality 中序号空洞与残差。
- pin_ns 为手推架进入末端静止范围且不再离开时的首帧，pin_adjacent_ns 给相邻采样，**不能代替真实比赛停表信号**。first_clear_ns 从此后第一次确定板和棋已分开处计算。报告同时给推板停止后总漂移及确认分离后的可拟合段。确认开缝后再次贴板则不给自由滑动拟合。
- 对无碰撞滑行以 [SciPy 稳健最小二乘](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) 拟合二维位置和末端平台。沿运动方向位移为 d·q·(2−q)，q=min(t/τ,1)，初速 2d/τ，减速度 2d/τ²。至少六个运动采样，残差和平台均须达标。仅以分离后第一组四帧无碰撞样本初始化 CPU 回放，之后的实测位置仅用于核验。窗口过短、明显低速或失配时不要强行给系数。
- 墙碰和双棋需同时看最小间隙及反向或第二枚响应。三帧入射与三帧分离的法向斜率只给表观比值，不能当作瞬时恢复系数。近距离未证实的碰撞为 near_unconfirmed。60 Hz 无法还原 5 ms 内接触冲量。固定底座表面、材料、墙体挠度与比赛不同都会影响迁移。
- 依照 [场地判定](../../arena.py) 平移 400×600 mm 虚拟门，四边距均严格大于半径才算入。模板是 6 条前沿与 4 条上沿的 24 个位置，实际墙后门线若与训练设置不符，应另配前沿为实测墙 x 减 400。报告中 nominal_strict_in 为数学值，at_pin 和 final 加了测量不确定带，贴线标 uncertain。observed_in_bracket_ns 给最后一次可证实在外及首次可证实在内之间的观测区间，采样间可能发生短暂跨线。出现过一次入门和最终停在门内分别记录。

## 和仿真的对应关系

[warp_match.py](../../win_lab/warp_match.py) 采用 30 g、半径 33.5 mm、平面运动、零重力以及 Euler 5 ms。棋与墙的 geom 摩擦首项为 0.30，车板 0.45。[arena_v2.py](../../strategy_v2/arena_v2.py) 的地面拖曳是独立外力，减速度取 min(μ×9.81, 速度/DT)，另限幅自旋力矩。关闭随机化默认 μ=0.32，开启时默认从 0.24…0.40 采样。[接触阻尼比](https://mujoco.readthedocs.io/en/stable/modeling.html)和摩擦分开处理。

原 [普通局结算](../../win_lab/device_arena.py) 固定两车，最多被动前进 3 秒，每 25 ms 检查一次全部棋子的最大平移速度，首次低于 0.5 mm/s 取分。金球检查每个 5 ms 物理步首次严格越线。此处只从释放后四帧的中点起重新播放，无权复原更早一帧的金球事件。原车板 300 mm，台架 294 mm，回放将近侧板面坐标对齐，未修正横向长度和边角。CPU 与 CUDA 不能假定数值完全一致。

transfer 按整条轨迹检查来源、地面、装配、run_id 和原图摘要。先以至少三条合格自由滑行搜索 0.16…0.50，再独立试墙碰与双棋各至少两条。若最优地面值在搜索边界、源码或模型变更，冻结模型不应直接使用。只有对未参与选择的真实独立轨迹复核后才能讨论修改仿真。所有报告均为离线输出。
