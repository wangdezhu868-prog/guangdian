# Mini 294 · 三次决策、抢先换线与停表滑行

[常规对抗复盘](results/reserve/review.html)　·　[金球复盘](results/g11/review.html)　·　[整套离线包](results/reserve/mini_reserve_lab.zip)　·　[日志接入](reserve_use.md)　·　[台架图纸](../hardware_v3/coast/README.md)　·　[独立滑行小包](../hardware_v3/coast_io/coast_cpu.zip)

**先保留默认 read 和金球 PPO。** 主模型在新棋阵上多赢 7 局，区间仍跨零。探索对照里，分别在 105 和 111 秒选招的两组决策树在共同样本上净多赢 23 局。它在试探后的 188 个局面中多赢 12 局。新一批已单独[锁定复验协议](results/confirm294/protocol.json)。这里的胜场都来自仿真。

要马上看一局，打开[常规复盘](results/reserve/review.html)，先选“失胜”，再按 105、111 秒按钮，比较改招前后的方向、进区棋和得分。准备实物先看[无墙滑行首印盘](../hardware_v3/coast/first.3mf)。Mini 麦轮版可调孔位留待到货实测。[通知第 5 页](../第十五届全国大学生光电设计大赛通知（第一轮）7709066092906025232.pdf)对棋子覆盖、携带和计分有限制，参赛设计继续采用四面开放平推。

## 这次车看到了什么

常规控制每 0.15 秒更新一次。麦轮车可沿四面平推，朝向保持固定。车身按 Mini 294 几何。实际发令前仍要独立检查急停、速度和传感器。新增代码只提供仿真与只读回放，未接驱动器。

|时刻|可用信息|允许动作|
|---|---|---|
|102 秒|从开局算起 171 行本机历史，守门阶段与对手位置新鲜度|沿用上轮冻结选择器。延续原反馈、试探、直清|
|105 秒|102 至 105 秒 11 次观测，本机最多 32 个棋子跟踪槽，已走的首招、阶段|比较 9 种两步组合。现在可以延续、清门、送棋，第二步暂定|
|111 秒|108 至 111 秒的 11 次新观测，当前棋子跟踪槽和已走的两招|只沿真实执行过的那条路重算延续、清门、送棋。定位过期时不新增干预|
|120 秒及之后|停表前每枚棋的位置、速度，静止后的坐标与比分|仅供训练、判分与复盘。模型不会提前看到|

105 和 111 秒的候选也开放给首招未出击的车辆。旧的两步策略对照仍按旧入口条件运行。只在新干预后启用既有的七速度采样器。对照“延续”仍逐拍反馈控制，可能主动回防、离门或换方向。这里的动作代表切换策略，不保证一定能碰到棋。

**对手意图是操作上的定义。** 针对每种动作预测对方在 1.2、3、6 秒时的请求方向，标签取结束前六拍平均请求速度，分停、回防、进攻、上移、下移。动作与保持续招的两个方向形成 25 类联合分布。对角线之外的概率和估计“改招会不会改变对手方向”。指令在限速和延迟之前读取，与实际位移、主观计划不同。不同轨迹来自同一仿真状态分叉，实体车无法看到未执行的另一条轨迹。复盘也给出 3 秒时的实际位移，便于发现指令受阻或被动移动的情况。

## 模型与公开依据

- 复用本工程跟踪器与 14 通道编码器。每枚棋共享一个小网络，用求和、最大值聚合，不靠槽位编号识别棋子。参考 [Deep Sets，NeurIPS 2017](https://papers.nips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html)及[开源实现](https://github.com/manzilzaheer/DeepSets)。
- 每步 58 维局部历史加 8 维变化量进入 64 维 GRU，拼接棋子集合、此前真实动作和本车策略阶段。对手模型只读本地观测。参考 [LIAM，NeurIPS 2021](https://github.com/uoe-agents/LIAM)。两条路线的方向变化参考 [Jaques 等，ICML 2019](https://proceedings.mlr.press/v97/jaques19a.html)。此处不把诱导本身作为胜利奖励。
- 预测方向和改向概率进入决策网络，同时估计常规效用增减、预警概率、双方当前已入区棋子的失分与新得分。参考 [Direct Future Prediction，ICLR 2017](https://github.com/isl-org/DirectFuturePrediction)。常规胜记 1、平记 0.5、负记 0。三成员平均收益扣除 0.4 倍标准差、0.15 倍预警概率增量、每额外预测丢 10 分扣 0.08、每额外预测对手增 10 分扣 0.04。只扣正向增量，最优值超过 0.025 才改。幅度为本项目的实验参数。
- 另训多输出 ExtraTrees 和独立两阶段倒推对照，依据 [Ernst 等，JMLR 2005](https://www.jmlr.org/papers/volume6/ernst05a/ernst05a.pdf)及 [MushroomRL 的 FQI 实现](https://mushroomrl.readthedocs.io/en/latest/_modules/mushroom_rl/algorithms/value/batch_td/fqi.html)。倒推先估第 111 秒动作相对延续的收益，再按棋阵做 4 折交叉预测。第 105 秒用预测的最大增益、交叉预测选中路线的实际返回值，或只看后续延续三种方式训练。后两种是本项目增加的分支对照。它们在主规则锁定后补充，单独报告，不用于替换主比较。
- 这些是针对本赛题的实现，未完整复刻论文实验。双方策略来自冻结对手池与固定干预，学习的是这些条件下的监督信号和动作价值。没有在线更新对手权重，也不能从仿真胜率推断现场排名。

[分支代码](reserve_arena.py) · [本机特征](reserve_inputs.py) · [模型训练](reserve_net.py) · [树模型](reserve_tree.py) · [倒推对照](reserve_backward.py) · [选招与输入检查](reserve_play.py) · [车端接口](reserve_live.py)

## 训练与留出设置

RTX 4060 Laptop GPU 上使用 MuJoCo Warp。训练域 96 个随机物理棋阵 × 12 种对手 × 2 个执方，共 2,304 个起点。每个起点从同一 105 秒状态复制 3 路，再从各自 111 秒状态各分 3 路，另重跑一次延续对照。十条终局路线高度相关。新增加的静止裁判核验会逐棋检查整个终场得分、记录两侧控制指令和预警。首次调试遇到重复分支分错上一步，断言阻止写出结果，失败文件保存在 results/reserve/incomplete_first。已固定重复分支所属父节点，启动前逐行检查十条编号无重无漏，并重跑训练组。正式训练不含这次中止的轨迹。

训练域 23,040 个终局中 23,006 个健康有效。105 秒和 111 秒分别有 2,279、6,885 条可训练决策样本。仅用训练组中棋阵编号除以 5 余数非零的 7,259 条训练，余下 1,905 条用于早停。3 个种子，最多 26 轮，选中第 17、14、12 轮，共 341,799 个参数。GPU 训练与导出流程计时 25.38 秒。全场绝对真值、最终比分、棋阵号、对手类型和对手请求指令均不进入选招输入。

另取两套新棋阵，标准与随机物理各 96 个，每套同样 2,304 个起点。前 8 个对手用于外部评估，后 4 个 read、press、chase、returner 为冻结同族自博弈。外部常规平局共享同起点独立运行的 PPO 金球胜负，未决金球不计胜。同族不附金球，只按常规胜平负效用。主比较只要求双方所选路线都有效。消融、回放与对手预测要求全部十路有效，预测还要求决策时可追踪。主比较以棋阵整组重采样，每个物理域内取样，共 16,384 次。预先要求胜率差 95% 区间下限严格大于零且发生额外预警的局数净差不为正。其它比较只作探索，未做多重检验调整。

[协议](results/reserve/protocol.json) · [训练前设置](results/reserve/design.json) · [训练记录](results/reserve/model/trained.json) · [留出前锁定](results/reserve/selection.json) · [主结果](results/reserve/report.json) · [倒推结果](results/reserve/backward.json)


## 主实验与对手预测

三组 6,912 个起点共生成 69,120 条相关终局，69,004 条健康。独立的配套金球 3,072 局均有效，其中 14 局未决。以下表内“预警局”指从第 102 秒起至少产生一次新增预警的对局。预警是仿真信号，不等同于裁判判罚。

|留出域|有效配对|首招后延续胜|三次决策胜|改过招|翻胜 / 失胜|预警局对照 → 新版|
|---|---:|---:|---:|---:|---:|---:|
|标准|1,528|962|965|91|11 / 8|99 → 97|
|随机物理|1,534|828|832|218|23 / 19|75 → 72|
|合计|3,062|1,790|1,797|309|34 / 27|174 → 169|

胜率 58.46% → 58.69%，差 +0.23 个百分点，按棋阵抽样的 95% 区间 [−0.33, +0.75]。新增预警局 2 局，消失 7 局，预警次数从 324 到 301。主比较未通过。另有 1,533 个有效同族配对，常规效用合计从 971.5 增到 975，平均差 +0.23 个百分点，区间 [−0.33, +0.81]。

第 111 秒收到新观测后，288 局的实际选择不同于第 105 秒预排方案，较按原预案执行多赢 24 局、少赢 21 局。这 288 局是选招有差异的配对，不能外推到全部局面。按第 102 秒首招拆开看，2,689 个未主动干预的局面净少赢 7 局，189 个试探局净多赢 10 局，184 个直清局净多赢 4 局。同一分组里两条路线的首招一致，这些数字只能回答首招之后怎样接招，无法证明把原本不试探的起点改成试探会赢。

**三秒后的对手方向**按三种我方动作分别预测，最后两列比较我方清门或送棋相对延续能否改变对手请求。AUC 衡量对改变与不改变两类的排序，不能当成成功诱导的比例。

|时刻与物理域|保持原方向|GRU 准确率|多输出树准确率|GRU 改向 AUC|树改向 AUC|
|---|---:|---:|---:|---:|---:|
|105 秒标准|36.05%|53.71%|55.24%|0.722|0.724|
|111 秒标准|37.05%|52.67%|55.22%|0.735|0.748|
|105 秒随机|32.96%|49.68%|49.90%|0.694|0.718|
|111 秒随机|32.76%|49.75%|50.50%|0.709|0.729|

标准与随机域分别有 1,508 和 1,515 个十路全有效的外部起点。三个窗口均未遇到定位过期。第 111 秒只比较模型实际走到的父节点。第 105 秒预测己方已入区棋在终局出区的 AUC，标准约 0.840，随机约 0.787。对手指令、棋子保护和胜负三项任务需分别考察。

[切换明细](results/reserve/diagnosis.json)里有 306 个十路有效且改变策略的局面。第 105 秒切换的 192 局中，3 秒后对手指令方向与延续不同的仅 16 局，车心相差至少 150 mm 的有 13 局。第 111 秒切换的 154 局中，分别为 28 和 32 局，两批有重合。306 局里有 31 局损失了本可保住的己方已入区棋，24 局保住了本会损失的棋。胜率净变动只有 8 局。不能把车身位移、改向、失棋当作胜负的等价信号。

## 多种算法在同一批局面上的表现

这里收紧到十路全部有效的 **3,023** 个外部起点。表中都是终局胜场数。所有方法在第 102 秒之前共用同一套控制，首招也相同。新加的两阶段树模型与上表多输出树训练目标不同。

|方案|标准|随机|合计|比延续多赢|预警局|
|---|---:|---:|---:|---:|---:|
|首招后延续|955|819|1,774|0|171|
|重复延续|957|815|1,772|−2|167|
|神经网络预排到底|953|826|1,779|+5|166|
|神经网络第 111 秒重算|958|824|1,782|+8|166|
|神经网络只看预期收益|958|831|1,789|+15|61|
|多输出树|952|823|1,775|+1|154|
|上版网络 relay|958|834|1,792|+18|169|
|上版网络否决送棋|958|830|1,788|+14|169|
|树模型仅在 111 秒判断|958|830|1,788|+14|168|
|按交叉预测选中路线回报学习 exact|952|834|1,786|+12|133|
|加入后续最大预期收益 max|965|831|1,796|+22|146|
|各自按后续延续学习 greedy|957|840|1,797|+23|141|
|第 105 秒一律清门|886|785|1,671|−103|45|
|第 105 秒一律送棋|941|809|1,750|−24|34|

- greedy 先评估现在改清门或送棋、接下来不再干预的收益，在第 111 秒以走到的局面再独立评估一次。两个窗口均要求观测有效且估计优势超过 0.025。训练目标为常规效用相对延续的变化，减去 0.15 倍预警事件差。它改招 875 次，翻胜 73、失胜 50，预警局增加 5、消失 35。相对延续高 0.76 个百分点，单项区间 [+0.10, +1.45]。标准域只多赢 2 场，随机域多赢 21 场。与 max 仅差 1 胜，差异区间 [−0.40, +0.49] 个百分点。
- [按首招和对手拆分](results/reserve/candidates.json)后，greedy 在沿用原策略、试探、直清三个分组净多赢 8、12、3 局。对 buzzer 反而净少赢 5 局。上版网络只在第 102 秒已出击的局面上判断第 105 秒是否切换。上版网络在试探组净多赢 19 局，直清组净少赢 1 局。前一轮单独随机物理留出中曾从 834 胜变为 832 胜，[旧结果](results/relay/report.json)与新结果不合并。按对手名或按结果挑打法都不适合作为车端开关。
- 这里的最优项经多项比较选出。后续复验必须冻结模型，在全新棋阵按所选路线配对，与本轮结果分开报告。即使通过，也只验证第 102 秒之后相对于同一首招的增量。还需从开局直接对照原 read 才能决定是否改变默认。

[复盘](results/reserve/review.html)收录外部和同族共 4,552 局。按棋阵编号、对手或执方筛选，左边选择对照、右边选择候选。每个起点的十条路线、静止与停表两套逐棋分数均已校验。左、右画面默认展示延续与本轮主神经网络。上版网络和多输出树的路线号见上方说明。独立两阶段树的路线另见 [back_paths.npz](results/reserve/back_paths.npz)，行序依次为标准、随机，每组按照对手、棋阵、红白排列，编号为第 105 秒动作乘三再加第 111 秒动作。

留出组全部外部健康分支中，含重复对照在内，30,651 条轨迹有 165 条在停表后变分，其中 38 条改变常规胜平负。车上七速度采样逻辑用 CPU 重算 2,680,920 次，所选号与输出速度均无差异。这个对照无法覆盖实车转向误差和制动延迟。

## 金球专项

[金球 G11 报告](results/g11/金球G11两阶段换线.md) · [首球时间曲线](results/g11/review.html) · [金球 CPU 组件](results/g11/g11_cpu.zip)

GPU 独立运行 960 个新金球起点、3,840 条分支，与常规配套金球分开记账。原 PPO 473 胜，重复对照 467 胜，G11 视觉、接触与对手抢棋预测融合控制 471 胜。主差 −0.21 个百分点，95% 区间 [−3.02, 2.60]，有预警的局数从 84 增至 86。仅视觉 479 胜，无显式抢棋预测 467 胜。保留原 PPO。触板仍是仿真代理。

G11 在前 8 秒先得分的场次从 326 增到 360。多出的 34 场中，15 场只是提前获胜，另有 19 场是两打法最终只有一条获胜的净差。8 秒后原 PPO 又独赢 28 场，G11 只独赢 7 场，抵消早期优势。对手前 8 秒的获胜场次也从 267 增至 292。不能只训练尽快完成推送，需要同时评估让出的反击路线。对手下一次确有单半区新触棋时，G10 判对 80.92%，计无事件等共五类后为 57.88%。新鲜定位时相对保持当前半区的增量很小，定位过期时尤其不可靠。

## 怎么用实物检验仿真

- [滑行试架](../hardware_v3/coast/README.md)、[装配图](../hardware_v3/coast/layout.png)、[一盘 6 件 3MF](../hardware_v3/coast/coast.3mf)、[无墙装配](../hardware_v3/coast/release.step)、[双棋装配](../hardware_v3/coast/pair.step)、[13 组试验表](../hardware_v3/coast/matrix.csv)。复用 D54 手推 A 面和 N04。整盘实心理论 278.91 g，先做无墙滑行只需其中两件，已另排 [C01 与 C03 首印盘](../hardware_v3/coast/first.3mf)，实心理论 89.54 g，按示例单价和损耗约 8.6 元。试架留在台下。车上仍按 Mini 麦轮版，安装孔、负载余量等实测，不做闭合藏棋结构。未实物打印或接电机。
- [制动差异报告](results/reserve/制动差异.md)排除重复对照后，训练域 20,705 条有效终局中 121 条在停表后变分，30 条常规胜平负变化。停表后 78 枚次进区、80 枚次离区。仅用自由减速公式会错判 98 枚次。静止判定每 25 ms 检查全棋平移速度低于每秒 0.5 毫米，最多 3 秒。停表时仿真直接固定车身，无法据此推出实车制动距离。先做无墙自然释放，再做报告中的约 19.4 mm 偏碰间隔。间隔是相对位置试验条件，不能当成实车控制阈值。
- [原项目采集流程](../hardware_v3/coast_io/README.md)和[独立 CPU 包说明](../hardware_v3/coast_io/CPU.md)。独立包解压后进入含 verify.py 的目录，具备依赖时运行 `python -I -B verify.py`。23 条合成轨迹生成的 95 份 JSON 与原项目一致。原项目仿真器变化时，需要重新导出独立包内的静态 MJCF。
- 对合成数据调地面参数后，4 条自由滑行的末点误差中位数从 7.93 降到 0.78 mm。额外改变阻尼后，两条撞墙样例的中位误差从 8.51 降到 1.30 mm，双棋最大误差反而从 7.36 增到 10.27 mm。阻尼试验是在看到首轮留出误差后增加，样本少，未更新仿真默认值。新台架仍需真实摩擦、墙板弹性和多棋堆积测量。

## 联调与复现

[完整离线包](results/reserve/mini_reserve_lab.zip)包含此前各轮的车端模型、硬件文件和本轮 CPU 接口，不含完整训练数据及 Python 安装轮。按[只读示例](reserve_use.md)联调。当前模型 [ONNX](results/reserve/model/reserve.onnx) 在本机 64 条样例上与 CUDA 最大绝对差约 6.26×10⁻⁷，棋子槽位倒序后最大变化约 1.79×10⁻⁷。最后一次本机 CPU 单条推理和选招 P95 约 0.59 ms，不含感知、首招模型、定位和通信。导出时有动态 GRU 批量的通用提示，已复核 1 条与 64 条。神经网络和倒推对照各用红白两侧 800 帧验证默认控制不变。另有强制触发验证三个窗口，强制结果不计入胜率。

[日志掉线复核](results/reserve/stream.json)分别在红白两侧模拟了定位、雷达、视觉各丢 5 次。车端超时给出零速度并重置历史，102 秒报告保留，105、111 秒未再触发。GPU 中不新鲜时屏蔽当次新干预，之后可重新判断，两者处理不同。不能把单独网络输出一致解释为整车闭环已经验证。

原工作区不用重新训练也能运行只读核验。完整重跑只在项目独立副本进行，保留此前所有策略与模型、两个新硬件目录以及 G11 产物，将副本内的 results/reserve 设为全新输出目录。下列 PowerShell 命令从项目根执行。使用原有 GPU 环境，树模型训练用装有 scikit-learn 1.6.1 的系统 Python。每步完成后再继续，保留已有结果的目录会触发保护。强制 GPU 并行顺序和浮点漂移均可能影响复现值。

```powershell
$gpu = ".\.venv-strategy-gpu\Scripts\python.exe"
New-Item -ItemType Directory -Force strategy_v2/results/reserve/model
& $gpu -m strategy_v2.reserve_protocol freeze
& $gpu -m strategy_v2.reserve_arena fit
& $gpu -m strategy_v2.reserve_protocol fixed
& $gpu -m strategy_v2.reserve_protocol noise
& $gpu -m strategy_v2.reserve_data
python -B -m strategy_v2.reserve_tree
& $gpu -m strategy_v2.reserve_net freeze
& $gpu -m strategy_v2.reserve_net fit
& $gpu -m strategy_v2.reserve_report freeze
python -B -m strategy_v2.reserve_backward
& $gpu -m strategy_v2.reserve_arena fixed
& $gpu -m strategy_v2.reserve_arena noise
& $gpu -m strategy_v2.reserve_report
& $gpu -m strategy_v2.reserve_study
& $gpu -m strategy_v2.reserve_back_eval
& $gpu -m strategy_v2.reserve_candidates
& $gpu -m strategy_v2.reserve_view
& $gpu -m strategy_v2.reserve_brake --write
& $gpu -m strategy_v2.reserve_verify | Set-Content strategy_v2/results/reserve/cpu.json -Encoding ascii
& $gpu -m strategy_v2.reserve_stream_test | Set-Content strategy_v2/results/reserve/stream_rerun.json -Encoding ascii
Copy-Item strategy_v2/results/reserve/stream_rerun.json strategy_v2/results/reserve/stream.json
.\.venv-strategy-gpu\Scripts\python.exe -B -m pytest -q -p no:cacheprovider strategy_v2/tests/test_reserve.py strategy_v2/tests/test_reserve_extra.py strategy_v2/tests/test_g11.py hardware_v3/coast/test_coast.py hardware_v3/coast_io/test_coast_io.py strategy_v2/tests/test_relay.py strategy_v2/tests/test_g10.py hardware_v3/near_touch/test_rig.py hardware_v3/near_touch_io/test_near_touch.py hardware_v3/tactile_fit/test_weigh.py strategy_v2/tests/test_pulse.py strategy_v2/tests/test_g9.py strategy_v2/tests/test_g8_gold.py strategy_v2/tests/test_g8_results.py strategy_v2/tests/test_lanes.py strategy_v2/tests/test_lanes_recorder.py strategy_v2/tests/test_watch.py strategy_v2/tests/test_endplan.py strategy_v2/tests/test_feint_plan.py strategy_v2/tests/test_mind.py tests/test_watch_alt.py hardware_v3/tactile/test_tactile.py hardware_v3/touch_io/test_touch.py | Out-File strategy_v2/results/reserve/tests.txt -Encoding utf8
& $gpu -m strategy_v2.reserve_pack
```

[224 项测试记录](results/reserve/tests.txt) · [CPU 检查](results/reserve/cpu.json) · [压缩包验收](results/reserve/bundle.json)
