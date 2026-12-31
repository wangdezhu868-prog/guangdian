# 光电赛题一 · 智能车象棋对抗

294 mm 四面推板，麦轮固定航向。双摄识别散放棋子和对手，整片估值后决定抢棋、推送、守门或清门。这里保留 V3 实际运行链、早期对抗研究、整车设计，以及可操作的 3D 训练游戏。

[主战运行时](src/match_runtime/runtime.py) · [配对验收](src/match_runtime/policy/verification.json) · [弈锋](game/README.md) · [机械装配](hardware_v3/mechanical/README.md) · [整车电路](hardware_v3/electronics/dm_s2325.md) · [跨设备交接](RESEARCH.md)

![弈锋对抗界面](game/qa/wide.png)

## 新设备从这里开始

已随源码提供推理权重、策略、验收分片和构建好的游戏界面。下列命令使用 Windows PowerShell 和 Python 3.12，任选短路径克隆。日常回放不需要 GPU，首次安装依赖后可离线运行。

~~~powershell
git clone https://github.com/wangdezhu868-prog/guangdian.git
cd guangdian
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-runtime.txt
& $py -B -m src.match_runtime.policy.report src/match_runtime/runs/windows/paired
& $py -B -m src.match_runtime.runtime --ticks 2 --fixed
& $py -B -m src.match_runtime.runtime --team white --golden --ticks 1 --fixed
~~~

运行 **弈锋** 时执行下方命令。浏览器在本机打开，可以玩人机、双人或双 AI。关闭时在终端按 Ctrl+C。

~~~powershell
& $py -B -m game.server --open
~~~

训练、设计与历史复验请看 [RESEARCH.md](RESEARCH.md)。[补充数据](https://github.com/wangdezhu868-prog/guangdian/releases/tag/research-7b03d5d) 只在重做特定实验时下载。当前默认分支带已训练的候选策略，另有 [BR2 实验分支](https://github.com/wangdezhu868-prog/guangdian/tree/exp/v3-controller)，该分支的新选项尚未训练。

## 当前设计

**无刷四驱主控板**　[H750-DM 设计复核](hardware_v3/electronics/h750/README.md)。主板使用 12 V，四驱独立供电。比赛固件尚未切换。基于内部 UniBoard 的原板和生产资料仅可在有权限的原设备上取用。



**V3 唯一主战入口**　[运行时](src/match_runtime/runtime.py) · [高层策略](src/match_runtime/policy/actor.py) · [整场验收账本](src/match_runtime/policy/verification.json) · [实车标定](src/match_runtime/calibration/__main__.py)

294 × 294 mm 四面固定板，麦轮锁航，左门回防点 (640, 1000) mm，右门镜像 (2360, 1000) mm。联调轮速预算 0.30 m/s，原厂固件，主机换向插零默认关闭。命令行只做闭环回放，不会连接串口。

```powershell
# 从仓库根目录运行
$py = '.\.venv\Scripts\python.exe'
& $py -B -m src.match_runtime.runtime
& $py -B -m src.match_runtime.runtime --team white --golden
& $py -B -m src.match_runtime.policy.report
```

## 验收结果

**当前是已完成第一轮复验的候选运行时。随机制动组的整场胜率差区间跨零，尚未通过主验收，未打正式标签。** 对照为 whole294 + 原金球 PPO。表中胜平负均按本车视角，整场平局仍需称重。区间按棋阵配对计算。

| 工况 | 有效整场 | 基线整场胜率及 95% 区间 | V3 整场胜率及 95% 区间 | 胜率差及 95% 区间，百分点 |
|---|---:|---|---|---|
| 随机制动 | 1022/1024 | 7.14% [5.18, 9.30] | 8.22% [5.97, 10.65] | +1.08 [−1.66, +3.91] |
| 制动 80% | 1017/1024 | 5.11% [3.54, 6.78] | 7.47% [5.62, 9.43] | +2.36 [+0.10, +4.72] |

| 工况 | 常规胜/平/负，基线 → V3 | 独立金球胜/平/负，基线 → V3 | 整场胜/待称重/负，基线 → V3 |
|---|---|---|---|
| 随机制动 | 41/245/736 → 27/272/723 | 155/15/854 → 192/6/826 | 73/7/942 → 84/0/938 |
| 制动 80% | 27/233/757 → 30/241/746 | 125/13/886 → 171/4/849 | 52/3/962 → 76/0/941 |

| 整场分组 | 随机制动，基线 → V3 | 胜率差及 95% 区间，百分点 | 制动 80%，基线 → V3 | 胜率差及 95% 区间，百分点 |
|---|---|---|---|---|
| 执红 | 47/512 → 37/512 | −1.95 [−6.25, +2.34] | 24/509 → 40/509 | +3.14 [−0.20, +6.67] |
| 执白 | 26/510 → 47/510 | +4.12 [+0.20, +8.09] | 28/508 → 36/508 | +1.57 [−1.97, +5.14] |
| 对 raid | 16/256 → 16/256 | 0 [−3.91, +3.91] | 11/254 → 12/254 | +0.39 [−3.13, +3.91] |

独立金球每组 1024 对，随机组净增 37 胜，压力组净增 46 胜。随机组常规赛执红少 14 胜，对 raid 的整场执红少 7 胜、执白多 7 胜。分组为诊断用途，未做多重比较调整。两组分别排除 2、7 对未按时停稳的常规赛。若将被排除对全部作 V3 负、基线胜，80% 组差值区间降至 [−0.68, +4.10]。我方限速、前后摄观测，对手保留原速度与模拟跟踪条件，绝对胜率不能外推至实车。

### 动态双摄复验

```powershell
$cases = 'center','partial','close','gaps','wide'
& $py -B -m src.match_runtime.runtime --team both --layouts $cases --save src/match_runtime/runs/timing.json
& $py -B -m src.match_runtime.runtime --team both --compare --fixed --pursuit --layouts $cases --save src/match_runtime/runs/pursuit_recheck.json
```

若输出已存在，去掉 `--save` 和路径即可复跑。单核 CPU，前后摄交替识棋，对车搜索从前摄开始，确认后在原曝光仍有效时复查该镜头，失效后轮查。前摄截边辅助每拍运行。合成动态图像来自 14 枚实体接触模型，30 拍共 4.5 秒，常规赛短回放随后停车 1 秒结算。棋阵来自查表库，结果仅用于检查执行链。

- **实测时钟**下 300 拍均交付，三网、记忆、规划、策略到 D 帧的计算 P50/P95 为 74.29/78.98 ms。含等待的曝光至 D 帧为 105.06/108.42 ms，1 帧超过 120 ms。采用 150 ms 决策节拍，在前一决策后 50 ms 曝光，不含相机硬件、绘图、物理仿真、模型加载和真实串口传输。对手退出量程后 V3 的 10 次短回放得分均为零。
- **跟进对照**用相同的跟进规律和 85 ms 模拟交付延迟，均执行真实 ONNX、影像记忆、底盘量化、100 Hz GMR 及接触物理。10 对全都在第 4 拍出现不同速度，4 对得分上升、5 对持平、1 对下降。基线 138 分，V3 168 分。红方 gaps 从 11 降至 0。修正单次漏检即换镜头之前，同条件为 111 → 3 分。跟进时的得分提升不代表失去视野后仍可完成推棋。
- GPU 整场使用交替棋子曝光、双视野几何近似和历史棋子信念模型。单车运行时使用真实 ONNX 及接触推演。两者在对车漏检、盲区恢复和失去定位后的动作上仍有差异，暂无实拍双摄、真实制动表或实车胜率。

## 复验与训练

已有分片复算只需要 CPU。下列跨模块回归和 GPU 实验请先配置 [研究环境](RESEARCH.md)，原机为 Windows 和 RTX 4060 Laptop。训练与验收分别用新的运行目录，机器资源充足时再启动。

```powershell
# 已通过的 234 项单进程回归
& $py -B -m pytest -q -p no:cacheprovider src/match_runtime/tests `
    strategy_v2/tests/test_mini_motion.py strategy_v2/tests/test_mini_gmr.py strategy_v2/tests/test_mini_lane.py `
    strategy_v2/tests/test_mini_plan.py strategy_v2/tests/test_mini_plan_verify.py strategy_v2/tests/test_mini_push.py `
    strategy_v2/tests/test_whole294.py strategy_v2/tests/test_whole294_stream.py `
    rival_vision/test_gold_clock.py rival_vision/test_phase_dwell.py rival_vision/test_push_memory.py `
    rival_vision/test_plate_rules.py rival_vision/test_plate_loop.py
& $py -B -m src.match_runtime.policy.train train --folder src/match_runtime/runs/retrain
& $py -B -m src.match_runtime.policy.train verify --folder src/match_runtime/runs/recheck
& $py -B -m src.match_runtime.policy.report src/match_runtime/runs/windows/paired
```

无参数 report 复算随仓库提供的账本和模型绑定。上方最后一条命令还校验原始分片。核对新验收结果时，将参数换为 `src/match_runtime/runs/recheck/paired`。

- 常规赛沿用 whole294 的循环网络和残局策略。PPO-Clip 用整场终局配对胜差微调高层，分别决定开局是否进站、对手侵入时是否回防、首次棋群机会是否整片横移或走中线。前 24 秒允许发起新选项，执行中保护推棋段。其余时刻由底层策略持续控制。金球独立重摆，以首入为奖励训练开局模式，放宽远端占位的 10 号技能和快速切换交给原 PPO 在每次新决策时选用。冻结检测器与底层网络。
- 训练对手池每 8 份含 3 份 raid，另有 PPO、BR2、BR3、假回防和镜像对手。常规赛镜像席使用本轮策略快照，金球对应席用原 PPO。双方共用同一套规则，同色棋完整投影进入己门且落地才计分，异色 0 分。固定平面仿真中棋子始终接触地面。
- 独立验证每域 128 阵 × 4 对手 × 红白两席，两个系统共用同一起点、噪声和配对重摆。两组我车均用等比例限幅、原厂 10 ms 采样、前后摄可见范围和轮换、取像延迟、通信抖动与里程偏置。对手保留历史模拟定位和速度条件。GPU 使用几何观测代理，真实三网推理、盲区接触预测与整片查表另在动态合成图像上闭环检验。
- 训练起始种子 175000000，随机四向制动 75%–105% 验收从 181000000 开始，80% 压力域从 183000000 开始，金球棋阵统一另加 500000。常规 120 秒静止结算，平局才接入各自 60 秒金球。仍平保留待称重。异常按整对排除，16,384 次 Bootstrap 整阵重采样，同一阵的颜色、对手、两臂和重摆始终绑定。

## 模型与实车接口

- 版本库内有 `src/match_runtime/policy/actor.json`、`src/match_runtime/planner/plate_bank.json`。随仓库提供 `vision_net/xiangqi11n.onnx`、`rival_vision/results/quality/model/foot.onnx`、`rival_vision/results/edge/model/edge.onnx`，保留相邻的 `fit.json` 与质量模型的 `threshold.json`。底层控制依赖 `strategy_v2/results/whole294/mini294_full_lab.zip` 和同目录清单。运行时所需模型均随本次发布提供。
- 保留旧模块的原路径用于导入、场地构建和加载模型。运行依赖 NumPy、SciPy、OpenCV、ONNX Runtime、MuJoCo、Pillow、PyYAML。动态渲染还需本机中文字体和原合成素材。
- 每个回合在停车状态初始化一次 `Runtime.from_calibration(path, side=0, golden=False, start_ns=start)`。红为 0，白为 1。以同一 BOOTTIME 时基调用 `infer(images, exposure_ns, pose)`、`decide(now_ns, own_mm)`，图像为前后 BGR，曝光位姿为场地毫米和顺时针角度。错峰时两路各传时间戳和当时位姿。用 `packet(...)` 按新指令与 40 ms 心跳生成原厂 D 帧，传入最新反馈、位姿时刻、弧度航向及独立物理许可。默认禁止运动。实际采集、物理急停、串口收发与裁判停赛信号由车端宿主负责，金球首入应立即停机。

## 到货 1 小时标定

```powershell
$dir = 'src/match_runtime/calibration/measurements'
$cfg = 'src/match_runtime/calibration/device.json'
& $py -B -m src.match_runtime.calibration --help
& $py -B -m src.match_runtime.calibration init $dir --setup Mini01 --wheel stock
# 按帮助填写 camera.csv、braking.csv、slip.csv、neutral.csv 后执行
& $py -B -m src.match_runtime.calibration export $dir --setup Mini01 --wheel stock --out $cfg
& $py -B -m src.match_runtime.calibration check $cfg
& $py -B -m src.match_runtime.policy.train verify --calibration $cfg --folder src/match_runtime/runs/measured
```

四项实测覆盖双摄外参与曝光延时、空载及带载四向制动、原轮和硅胶轮滑移、下位机是否采到主机插零。只有合格的实车记录才允许显式启用 `enable_host_neutral_dwell=True`。车端默认保持 0.30 m/s，0.65 m/s 仅是场地验证后的上限。实测回灌读取镜头平面、制动系数、视觉及写入延迟，滑移残差和带载停距留作验收依据。

<details>
<summary>旧版实验、游戏与资料导航</summary>

[历史 Mini 联调记录](strategy_v2/mini_execution.md) · [同色计分](rival_vision/plate_rules.md) · [到货核对](hardware_v3/mini_intake/README.md)

**实时多模态控制**　[观看仿真对抗与预测回放](strategy_v2/results/flow/replay.html) · [实验报告](strategy_v2/多模态实时推棋实测.md) · [含视觉与策略的独立包](strategy_v2/results/flow/flow_active.zip)。使用 300 ms 循环预测和 150 ms 动作判断，联调入口为 `FlowLivePolicy` 和 `SensorLoop`。

**弈锋 · PUSH ARENA**　[操作、规则和开发说明](game/README.md)。人机练习、双人同屏和 AI 自主对抗均可用，支持金球、回放和比赛事件导出。

**动态守门实测**　[什么时候出击、如何识别对手和回放结果](strategy_v2/动态守门与出击实测.md) · [独立车载包](strategy_v2/results/dynamic_guard/dynamic_guard_portable.zip) · [出击逐局表](strategy_v2/results/dynamic_guard/departures.csv)。`DynamicLivePolicy` 默认延后守门，实验模型需显式启用。

**前一轮策略实验**　[延后守门和金球专训](strategy_v2/策略推进与新棋阵验证.md) · [车载包](strategy_v2/results/strategy_next/strategy_next_portable.zip) · [完整结果表](strategy_v2/results/strategy_next/trials.csv)。延后守门需显式传入 `bank_threshold=4, bank_after_s=20.0`。

**2026-12-12 V2 接手入口**　[代码审查与 GPU 对照结果](strategy_v2/审查与实战复核.md) · [车载接口](strategy_v2/VISION_DEPLOY_NOTES.md) · [独立策略包](strategy_v2/results/strategy_v2_portable.zip)。以下保留旧版 win_lab 基线说明。

[按可见棋势换打法](win_lab/自适应打法.md)提供成套 GPU 对抗与单车决策入口。双车碰撞、四面相机的模拟观测、整带推棋规划、战术切换和策略搜索都在 CUDA 上执行。单车入口接受场地坐标下的相机棋位，输出当前动作、所用战术与二维速度。

冻结的“两门机会切换”模型已在本机 RTX 4060 Laptop 上接通 32 枚棋的视觉消息。下面的命令用已识别棋位运行一次显卡决策。[固定对手盲测](win_lab/results/device_campaign/GPU策略盲测报告.md) · [不同对手与战术切换实验](win_lab/results/device_campaign/临场换打法对照.md) · [可切换红车视角的对抗回放](win_lab/results/device_campaign/临场换打法.html)

```powershell
& '.\win_lab\gpu_physics_env\Scripts\python.exe' -m win_lab.live_device vision_net/sample_plan_input.json --team red --own 200 1800
```

准备实车时，从 [Mini ROS 小车资料总览](小车资料整理/README.md) 进入，可按车型查组装路线、底盘接口和推棋工程的上车条件。

新一轮[四面推棋胜负实验](win_lab/README.md)比较持续清对方门、中场截高价值棋带、整场扫长边、末段切换、预测对手回应和从对局中学习开局。[连续扫边对清门回放](win_lab/results/扫边对清门.html)

本机 RTX 4060 Laptop 可以运行 GPU 视觉、批量双车碰撞和策略网络训练。下列命令启动相机闭环。已完成一场 120 秒模拟赛，共 480 次 GPU 检测，单次检测中位数 11.77 ms。[GPU 运行说明](win_lab/GPU.md) · [视觉实测](win_lab/results/neural_gpu/neural_match.json) · [离线回放](win_lab/results/neural_gpu/neural_match.html)

```powershell
& '.\.venv\Scripts\python.exe' neural_match.py --device cuda --red poach --white intercept --seed 9200 --out win_lab/results/neural_gpu
```

按 **300 × 300 mm 方车、四边都能正推、航向对齐场地轴** 建模。当前入口使用 Ultralytics YOLO11n 检测整帧，SciPy Dijkstra 计算车心入位路线，Pymunk 7.3.0 / Munk2D 模拟推板、棋子、墙及对车的接触。[双车回放](results/四面平推对抗.html) · [单帧推带与落点](results/四面平推建议.png) · [开局对抗实验](policy_lab/README.md)

## 在本机运行

下列命令从工程根目录执行。权重已随工程提供，推理和仿真离线运行。新环境使用 `python -m pip install -r requirements.txt`。主程序只在需要识别照片时加载 ONNX。

```powershell
python analyze_frame.py vision/example/camera.png --calibration vision/example/calibration.json --team red --robot 200 1800 --opponent 2800 200 --output results/frame_plan_300.json --map results/四面平推建议.png
python replay.py --red stage --white direct --view local --seed 4500 --output results/我的对抗.html
python neural_match.py
python -m pytest -q
```

示例照片检出 32 枚。规划器建议从棋堆右侧入位，车心由 **(1991.3, 1100)** 向左推动到 **(383.5, 1100) mm**，无需掉头。该候选含入位共让 23 枚棋移动超过 2 mm。对手在单推复算中固定，模型预测约 **8.97 秒，分差 +15.48**。小数表示棋种识别的不确定性，正式得分取整数。[识别叠图](vision_net/recognition.jpg) · [候选、棋子编号及落点](results/frame_plan_300.json)

`--robot` 和 `--opponent` 都指车心，世界坐标原点在场地左上。相机随车时用棋面高度的四点标定及曝光时刻的位姿，`--yaw` 按顺时针角度计算。省略对手坐标时，单推复算只包含已观测棋和己车；实车仍需近场避障。`--shortlist 3` 可减少接触复算数量，`--objective rate` 按分差／秒排序。通过 JSON 输入时，同一入口也接受多帧融合后的棋子地图。[相机标定与棋心关联](vision/README.md)

策略和视觉有各自的计算预算。本机 CPU 上，同一幅 32 棋观测在预热后重复 6 次，纯规划复算 1、3、7 条候选分别约 39、111、253 ms（中位数，7 条是该帧所有保留候选）。联赛控制器在需要新动作时用几何快筛，视觉帧可以独立更新。多帧关联按场地坐标距离贪心配对，并加上队色、棋种和可见区域门控；最近距离逐对匹配可对照 Norfair 的开源实现。本工程的计分约束、短时记忆参数和相机到场地坐标变换见实现。[Norfair 跟踪器](https://github.com/tryolabs/norfair/blob/master/norfair/tracker.py) · [本项目棋心关联](vision/tracking.py)

## 棋子视觉

官方 YOLO11n 结构、检测损失及训练器保持原样。用赛题黑底红／白字训练 14 类，320 张合成训练局面，40 轮。单帧一次 512 × 512 前向。原作者 VinXiangQi 的公开小模型也做了直接迁移对照：在同一张比赛风格合成图上，阈值 0.25 时定位 32/32，阵营和棋种同时正确 6/32。[YOLO11 官方模型](https://docs.ultralytics.com/models/yolo11/) · [公开象棋权重对照](external_eval/README.md)

| 单帧测量，中位耗时 | 1 枚 | 8 枚 | 32 枚 |
|---|---:|---:|---:|
| Ryzen 7 7840H，4 线程，FP32 ONNX | 23.09 ms | 22.96 ms | 23.47 ms |
| RTX 4060 Laptop，FP16 | 12.59 ms | 12.33 ms | 12.40 ms |

以上为检测路径，未计相机曝光、定位或整条策略的耗时。32 枚时 CPU P95 为 24.53 ms。INT8 ONNX 为 3.09 MB，在这台 CPU 上为 41.54 ms，默认采用 FP32。训练端和车端可分开运行。[权重、版本、测试口径与从头复现](vision_net/README.md)

另用不同的透视渲染程序生成 12 个法定阵容，384 枚全部定位且阵营正确。默认把低可信和超出同色库存的身份设为未知，最终 **347 枚给对分值、9 枚给错、28 枚拒识**。这些数据使用合成图和理想标定。对单帧中的高分棋仍值得用后续帧核验，尤其是会改变首选推带的帅／将。[逐项视觉结果](vision_net/camera_report.json)

另跑了一场从像素到决策的 **120 秒闭环赛**。双方各自轮询四面固定局部相机，每车 2 Hz、每面 0.5 Hz，共 480 次实际 ONNX 检测。控制器通过棋心关联器接收视觉结果；自身位姿及 1 m 内对车位置来自独立的理想定位代理。种子 7719 打到 19∶10。该盘验证接口、视野丢失和控制连续性，开局的统计比较使用后面的换边实验。[网络闭环回放](results/neural_match.html) · [当时的相机图像](results/neural_match.jpg) · [网络调用和时延记录](results/neural_match.json)

## 四面推板与用墙

平板的每一条边都可持续正推，车体允许横移和纵移并锁定航向。620 次接触测试包含四向复验、不同端部偏移、密排和摩擦组合。在名义参数下，4 枚并排正推四个方向都保留 4/4，棋心偏离板中线 145 mm 的单棋没有横漂。偏移达到 165 mm 后，盘只前进约 60 mm 就绕过板端。随机密堆中，起初整个圆面位于板宽内的棋有 85.6% 留在最终板前带。这些是几何与假设摩擦下的结果，四向旋转共享棋阵。[接触数据和参数](contact_model/README.md) · [Lynch 与 Mason，IJRR 稳定推送论文](https://robotics.northwestern.edu/research/publications/stable-pushing-mechanics-controllability-and-planning.html)

两扇门开在短边中段。给长边上的棋换面、再向场内推时，棋心距墙至少要为车宽 300 mm 加棋半径 33.5 mm。当前进板预留 42 mm，因此侧路的目标棋心取距墙 400 mm。单兵实验证实：贴边组横送后距墙 41.4 mm，车无法到棋后正推；留身位组横送后距墙 399.8 mm，换面后成功入门。四块板省去了调头，仍需为车身预留入位空间。[三段推送关键位姿](policy_lab/results/staging.json)

## 对抗与学习

采用 RSS 2020 *Spatial Action Maps* 的空间端点、入位最短路和推进距离奖励思想。赛题的混色分值、四向动作、可清门及时间预算是本项目的适配。局内控制器使用 SciPy 最短路和几何快筛。单帧分析入口额外做 Pymunk 接触复算。作者发布的 DQN 面向单车将物体送入容器，可作为深度强化学习基线的来源。[Princeton 作者仓库、论文与训练代码](https://github.com/jimmyyhwu/spatial-action-maps) · [开局经验博弈方法与实现](policy_lab/README.md)

**四种开局换边实测 832 盘**，另用 192 盘检验留身位方案。对抗使用局部观测，局内反馈由模拟传感器产生。训练、首次留出、独立确认分别使用 12、8、32 个棋阵。独立确认集中的四类对手等权，取 120 秒终场分差。

| 第一手 | 32 个独立棋阵，512 盘平均分差 |
|---|---:|
| 直接抢棋 `direct` | −0.16 |
| 去对方空门 `raid` | −0.24 |
| 先打散 `scatter` | −0.79 |
| 先推长边 `wall` | +1.19 |

先推长边对直接抢棋的直接交手只领先 0.28 分。另取全新的 32 个棋阵比较留身位 `stage`，对直接抢棋为 −0.16，对贴边为 +0.92，两组区间均跨零。建议把**看清高收益带就直接回门、密堆需要侧移时给下一推留身位、中后盘清对手门里的有效棋**作为实车首先验证的三个动作。先去空门本身没有分数。金球时优先最早能送进的一枚。[确认集](policy_lab/results/confirmation.json) · [含换边与区间的留身位对照](policy_lab/results/staging.json)

两个开源学习方法也已运行。Nashpy 用 12 个训练棋阵的经验收益矩阵求零和均衡，选中去空门；MABWiser LinUCB 使用同一批模拟回报和开赛时己方可见的棋子数、两色分值及三条宽 300 mm 的推带特征，学习四种开局的预期终场分差。每方只在开局选一次，对手开局标签不作为输入。两者在 32 个独立棋阵上都选了去空门，平均 −0.24，当前数据没有显示学习开局优于直接抢棋。这里实际训练的是上下文多臂老虎机。顶刊 *Science Robotics* 的一对一足球可借鉴对手池、自博弈和动力学随机化，有别于此处的单次开局选择。[MABWiser 上游](https://github.com/fidelity/mabwiser) · [逐个棋阵的学习策略评估](policy_lab/results/bandit_confirmation.json) · [Haarnoja 等，Science Robotics](https://deepmind.google/research/publications/31284/)

```powershell
python -m contact_model.verify_push --seeds 12
python -m policy_lab.league --workers 8
python -m policy_lab.confirm --workers 8
python -m policy_lab.staging --workers 8
python opening_bandit.py --confirmation policy_lab/results/confirmation.csv
```

正式计分使用终场己色入己门、全棋不压线、直接接触地面，混入的异色棋单独计 0 分。完整赛制入口支持重新布棋的金球与质量判定。下例读取全景用于规则调试，局部观测的复现实验使用上面的联赛和回放入口。

```python
from arena import play_match
from contact_model import Arena
from policy_lab.controller import Controller
result = play_match(lambda t: Controller(t,"stage").control, lambda t: Controller(t,"direct").control,
                    arena_factory=Arena, seed=4500)
print(result)
```

实车未到位。首先需实测推板有效跨度、离地间隙、密堆满载速度及实际相机的帧率、曝光和字形。四向超声／激光雷达与 IMU 航向闭环的选型实验另见定位说明。旧版 240 mm 车体实验保留作历史基线。[定位实验](LOCALIZATION.md) · [旧版策略实验](results/策略实验.md) · [赛题研究与资料说明](RESEARCH.md)

</details>
