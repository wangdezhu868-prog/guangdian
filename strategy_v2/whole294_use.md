# Mini 294 从回放到台架

[全场复验报告](results/whole294/全场复验报告.md) · [双路复盘](results/whole294/review.html) · [传感器接入](whole294_stream.md) · [实物验收顺序](../hardware_v3/gap100_io/bench.md) · [金球初筛](results/g12/README.md) · [金球解围方案](results/g13/README.md)

### 三分钟看懂一局

用近期 Chrome 或 Edge 直接打开双路复盘，无需联网。在“改变胜负”中选一局，左侧保留原始 read，右侧选三次决策。先点 102 秒定位第一次出击，再点 105、111 秒看方向预测和改招。到静止后核对两边实际进区棋。把右侧改成只走首招，就能区分首招与后两次调整的贡献。下方预测表始终对应主策略的实际路径。同一局内的路线共享开局和对手，切换路线没有增加独立样本。

两车以固定朝向平移，四面都可以推。回放显示到 120 秒，之后一帧为静止位置，按实际存下的画面间隔插值，仅作视查。金球结果附在平局旁，单独的金球轨迹看专项复盘。同系对手只比较常规赛。对手指令只在仿真训练和赛后评估中可见。模型只读本车历史和棋子轨迹。还没有实际 Mini 的实拍、执行器跟随和摩擦数据。

### 离线验证与数据边界

在解压后的根目录执行。Python 环境需有 NumPy 和 ONNX Runtime，第一项只用标准库。命令不会控制电机。样例输出使用未占用的文件名。

```powershell
python -B strategy_v2/whole294_check.py
python -B -m strategy_v2.whole294_study
python -B -m strategy_v2.whole294_reaction
python -B -m strategy_v2.whole294_verify
python -B -m strategy_v2.whole294_live --team red --models models --sample --out first_red.jsonl
```

- [回放检查](whole294_check.py) 解码每局，核对停表、静止比分及预警合计。[分解](whole294_study.py) 读配对结果表与预测表，复算负平胜变化、加赛概率敏感性和动作分解。[首招反应](whole294_reaction.py) 用留存的请求方向和模型预测复算第 108 秒判断。材料均有哈希校验。
- [控制器验证](whole294_verify.py) 重放新一批真实仿真输入，核对两方选招、概率、观测模式透传和三路断流。运行时长随机器变化。源仓库未在根目录追加生产模型，该脚本在需要时临时取上轮完整模型。直接运行 live 命令时请给解压包中的完整 models 路径。
- [流式接口](whole294_stream.md) 只记日志。默认 record_only 为真，记录 executed 为零。此时 105 与 111 秒是实际沿原路观测到的建议。若在 102 秒人为改走另一条路，必须重新采集后续画面。离线包包含已导出模型、分支统计表、复盘、图纸和点检资料。大体积的原始仿真快照、训练集、CUDA 环境单独保留在开发工程。

### 什么时候出门

|时刻|可观测信息与决策|
|---|---|
|常规全程|0.15 秒更新一次原策略、跟踪和运动控制。提前抢棋与回防等动作沿用原模型。|
|102 秒|171 条历史。当前在守门阶段且对手位置有效，若本地“领先概率减落后概率”低于 −0.14，选择条件试探。对手在归一坐标 x≥2080 mm 且距场地中线不足 580 mm 时展示侧翼，x<1640 mm 时尝试逼回防，其余转直清。其余守门且有效的状态中，仅当直清的树估值大于零且胜过试探才直清。否则延续。|
|105 秒|重新观察最近 3 秒的 11 帧和 32 个跟踪槽，比较延续、去对面清门、送己方棋。只让相对延续的最高净值严格超过 0.025 且定位新鲜的动作接管。|
|111 秒|根据 108 至 111 秒的 11 帧新观测、当前 32 槽记忆、阶段和实际走过的前两步重新选。如果对手已回防，仍按此时的三项估值决定是否清门。延续也会逐拍反馈。|
|120 秒后|停表，等到静止再判分。是否进入加赛以及加赛结局都不提供给选择器。|

102 秒及后续启用干预时，沿用工程的七速度局部避碰层。任何预警都需要结合录像人工复核。通知规定贴地滑动、禁止覆盖、夹持、托举或承托，正常争棋和主动反复冲撞的判定不同。按 Mini 麦轮版四面开放推板继续，尺寸和称重仍以实车检录为准，底盘孔位待到货后量。按 [Mini 到货清单](../hardware_v3/mini_intake/README.md) 检查后再考虑加工。

### 车上记录什么

102 秒会记录继续、试探、直清三个动作下的对手方向分布。105 与 111 秒则记录继续、清门、送棋。方向顺序为停、回防、进攻、上移、下移，按攻守归一坐标。三个时点都为替代动作记录 1.2、3、6 秒时的方向和改向预测。105、111 秒还提供 3 秒后相对延续分支的车心距离、该差值达到 150 mm 的概率及与改向同时发生的概率。方向真值取窗口末 6 拍对手请求命令的均值，早于延时、碰撞和限速。车心差是两种行动下**同一个对手**的位置之差。

特别留意 105 秒的 `revision_108`。它按**已执行**的首招选取 102 秒时对 108 秒的原预测，和在 105 秒看到反应后、假设此时继续原控制的更新值并列。total_variation 等于五类概率绝对变化量之和的一半，代表判断变化大小。模型和时距同时变化，不单独归因给视觉反馈。缺少有效先验时省略这个字段。这里用的是名义时刻，每个实测窗口可各自滞后不足 150 ms。默认观察模式的先验固定为延续，当前接口无法从手工干预的日志注入真实首招。

主比较 whole 用的是前一轮锁定的两组树集成模型，神经网络给出并行的预判。response 用“改向与否 × 车心差是否达标”四种情况的概率加权估值，independent 使用同一网络的直接估值头。forest 是同一训练样本上的新树，blend 对 response 和 forest 等权平均。四项都保留同一首招。上述输出可在复盘和 --method 参数中切换，命令行仍只读。神经网络两个头共享表征和辅助监督，因此两者之差只能比较读出方式。

### 公开算法与本项目实现

- [LIAM 开源实现](https://github.com/uoe-agents/LIAM) 提供从局部历史建模对手的思路。[Deep Sets](https://github.com/manzilzaheer/DeepSets) 与 [Set Transformer，ICML 2019](https://proceedings.mlr.press/v97/lee19d.html) 用于参考棋子集合的共享编码、掩码和注意力汇聚。工程采用 64 维 GRU、两个查询和棋子求和。
- [Social Influence，ICML 2019](https://proceedings.mlr.press/v97/jaques19a.html) 和[公开环境](https://github.com/eugenevinitsky/sequential_social_dilemma_games) 启发了比较自己换招后对手是否改向。工程以终局收益选动作，不为扰乱本身加分。
- 共享表征后分别估计动作结果参考 [Shalit 等，ICML 2017](https://proceedings.mlr.press/v70/shalit17a.html) 和 [CFRNet](https://github.com/clinicalml/cfrnet)。这里使用同一仿真快照分叉的成对标签，未实现论文中的分布平衡训练。联合方向、位移事件、损失权重和估值头是针对推棋任务的实现。未声称复现论文结果。
- [网络及损失](whole294_net.py) · [数据生成](whole294_data.py) · [新树](whole294_tree.py) · [动作估值](whole294_plan.py) · [主实验协议](results/whole294/protocol.json) · [模型对照协议](results/whole294/comparison.json)。

### 开发工程中重新跑

以下顺序适用于**另存的完整工程**，已有 reserve、confirm294 及模型档案，新的 results/whole294 目录尚未创建。禁止在现有结果目录混入重训产物。PowerShell 每条命令需检查成功后再继续。前两代档案的哈希固定，拷贝时保留原始字节。训练使用 PyTorch CUDA，仿真使用 Warp 和工程锁定的 294 mm 车体，命令逐个串行。树模型单独用装有 scikit-learn 1.6.1 的 Anaconda 解释器训练。

```powershell
$py = ".\.venv-strategy-gpu\Scripts\python.exe"
function Invoke-WholeTrial([string]$moduleName, [string]$phase) {
    $cmdArgs = @("-B","-u","-m","strategy_v2.whole294_$moduleName")
    if ($phase) { $cmdArgs += $phase }
    & $py @cmdArgs
    if ($LASTEXITCODE -ne 0) { throw $moduleName }
}
Invoke-WholeTrial gpu freeze
Invoke-WholeTrial data
Invoke-WholeTrial net
& D:\Anaconda\python.exe -B -m strategy_v2.whole294_tree
if ($LASTEXITCODE -ne 0) { throw "whole294_tree" }
Invoke-WholeTrial seal
foreach ($tag in @("standard","random")) {
    Invoke-WholeTrial gpu "gold-$tag"
    Invoke-WholeTrial gpu "play-$tag"
    Invoke-WholeTrial eval $tag
    Invoke-WholeTrial frames $tag
}
Invoke-WholeTrial eval final
Invoke-WholeTrial frames final
Invoke-WholeTrial check
Invoke-WholeTrial study
Invoke-WholeTrial reaction
Invoke-WholeTrial verify
```

此处按顺序列出复现实验步骤。实际可在控制器冻结后交叠 CPU 分析与下一批 GPU 采样。仿真分支含重复轨迹对照，接触数值漂移可能改变个别比分。盲测棋阵已用于这轮评估，后续调参须另取新棋阵检验。
