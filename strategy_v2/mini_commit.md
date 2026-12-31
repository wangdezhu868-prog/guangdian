# 对手出现时，车应该立即把回推换成冲刺吗

[策略与底盘总入口](mini_execution.md) · [第一组配对对抗](results/mini_commit/score.json) · [未参与训练的第二组](results/mini_interrupt/matches/score.json) · [模型逐局选择](results/mini_interrupt/selection.json) · [所用树模型](results/mini_interrupt/forest.json)

**进场阶段仍采用原网络切换条件，保护已经开始的推送。树模型保留作离线对照，未接管默认控制器。**

## 从相机看到动作

[上一轮](mini_plan.md)发现，只放宽 10 号金球冲刺推棋段的静态占位限制，仍保留进场检查和近距离横移，在新棋阵里净增 35 胜。本轮所有组都能选择该候选。为保持原有记录格式，`lag` 现在代表上述 push 方案，和上一轮名为 lag 的原版有区别。这轮只改何时接受网络提议，不改其他技能及路线生成。

1. [真实 ONNX 输出](../rival_vision/commit_trace.md)解释了白方在合成场景中的 12 拍提议。7 次为真实网络前向，5 次沿用上拍。切换头的 sigmoid 输出范围为 5.96% 至 11.13%，没有超过确定性运行时的 50% 门槛。5 对相邻冲刺前向中，4 对最新曝光不同，只有 2 对在两端都收到新图并新确认对手。输出值只表示模型的切换倾向，不能解释为进球概率。
2. [同帧三组回放](../rival_vision/commit_playback.md)比较 push、连续两次前向、连续两次前向且都收到独立新定位。白方后两组都在 0.75 和 2.25 秒切入冲刺，实际执行技能变化 8 拍，速度请求和底盘预览帧变化均为零。红方没有可触发的提议。0.75 秒的两个目标分别为 (1500, 1345) 和 (1500, 1354.9) mm，自车固定在 (1500, 1000) mm，两条路线起步方向相同。
3. [带车位反馈的进场试验](mini_commit_motion.py)从白方 0.75 秒两条已提交路线出发，保留原执行器和后续 34 mm 航点判据，按 150 ms 回送车位、10 ms 平滑、5 ms 积分。设静止释放或沿正 Y 匀速，首次采样分别延迟 10、40、160 ms，轮速预算分别为 0.30、0.65 m/s，共 [12 个配对工况](results/mini_commit_motion.json)。在 0.30 预算中，两条路线首次不同的量化请求出现在切换后 1.05–1.35 秒。在 0.65 预算中为 0.45–0.90 秒。只验证自由运动到首次进入推棋阶段的指令差异。起步状态是假设，冻结已提交路线，对手记忆自然变旧，不再送新图，不模拟新决策、超时门控、实物阻力和碰棋。这部分不能替代随车相机闭环。

## 配对对抗

每轮 120 张新棋阵，固定和扰动条件各 60 张。PPO、BR2、BR3、raid 四类对手，两种阵营，8 组 × 960 个配对开局。使用本机 RTX 4060 Laptop GPU、MuJoCo Warp、294 mm 锁航方车、前后有限视野几何观测、原厂 GMR 目标平滑和相同模型。每轮在进入新棋阵前逐项复现 120 个上轮 push 开局。新开局中对齐初始条件、驱动及传输延迟。首次不同速度请求之前和该拍核对物理状态、车位观测和对手命令。实际相机检测只运行在独立回放中。

网络每 300 ms 调用一次，两次调用间的 150 ms 沿用技能，不能再确认一次。执行器通常在旧路线完成、到期、停滞或切换头请求时采纳新路线。第一轮基线 8,090 次真实网络前向提议了 10 号，其中切换头主动请求为零，另有 7,817 拍复用。681 次前向当拍自然提交。448 局共 2,916 次前向具备可行 10 号、仍在执行不同技能且未自然切换。其余还包括已在执行 10 号的情况。需要区分没有主动请求和没有启动冲刺。

在上述 2,916 次中，2,820 次旧技能为 0 号回推，1,210 次已处于执行器标记的推送阶段。阶段标志来自航点进度，不保证确实接触棋子。只有继续执行同一技能且同一次提交的旧路线、相邻网络调用都具备上述条件时才累计次数。除 any 外不在推送阶段强制中断。自然切换和原近端避让不受此限制。

| 组别与附加切换条件 | 第一轮强制切换局 / 改速局 | 第一轮胜局 | 第二轮强制切换局 / 改速局 | 第二轮胜局 |
|---|---:|---:|---:|---:|
| lag 保留网络切换头 | 0 / 0 | 504 | 0 / 0 | 456 |
| late 1.2 秒后且至少连续两次 | 234 / 232 | 495 | 254 / 250 | 457 |
| now 首次符合就切 | 340 / 340 | 493 | 367 / 363 | 460 |
| twice 至少连续两次 | 238 / 236 | 495 | 254 / 253 | 459 |
| third 至少连续三次 | 158 / 157 | 488 | 188 / 188 | 451 |
| save 两次且路线缩短超过 194.4 mm | 120 / 120 | 500 | 118 / 118 | 450 |
| lost 两次且旧技能已没有可行新候选 | 149 / 147 | 505 | 184 / 182 | 459 |
| any 两次，推棋阶段也允许 | 394 / 393 | 474 | 416 / 415 | 438 |

**打断已经开始的推棋，在两轮中都比保护推棋少赢 21 局。** any 与 twice 只差这项保护。第一轮相对 twice 新增 5 胜、损失 26 胜，差值 −2.19 个百分点，配对 95% 区间 [−3.96, −0.63]。第二轮新增 10 胜、损失 31 胜，区间 [−4.17, −0.42]。两轮的机会数、换向数和告警率不同，不能据此推算每一次中断的代价。

单纯等两次再切换也没有稳定收益。第一轮比基线少 9 胜、第二轮多 3 胜。推测的“看不见对手就不要切”并未得到稳定支持。twice 首次介入时不可见的组，第一轮新增 1 胜、损失 8 胜，第二轮新增 17 胜、损失 11 胜。这是按首次介入条件分组，尚未单独验证删掉这个条件的策略。

把累计换向数除以各自所有有效仿真时长，基线约为 1.160 和 1.200 次/秒，twice 为 1.161 和 1.182 次/秒，any 为 1.213 和 1.215 次/秒。这里的换向以控制请求为准。

## 通过配对结果选择规则

切换问题的拆分参考 [Option-Critic 论文](https://arxiv.org/abs/1609.05140)、[开源 PyTorch 的终止与选项选择实现](https://github.com/lweitkamp/option-critic-pytorch/blob/master/option_critic.py)和 [AAAI 的切换代价研究](https://aaai.org/papers/11831-when-waiting-is-not-an-option-learning-options-with-a-deliberation-cost/)。本轮保留本项目训练好的 PPO 及切换头，仅在外部做干预。各次数门槛、距离代价均属工程对照，未复现论文训练，也未假定其结论可直接迁移到麦轮车。

学习器复用 [mini_race_fit 的 ExtraTrees 回归与数值导出](mini_race_fit.py)。只在每局首次有资格使用 now 时决策一次，后续遵循选中的整条切换规则。允许的选择为 lag、now、twice、third、save、lost。排除能在推送阶段提前介入的 any。若没有机会就保持 lag。对所有可选组都确认其首次干预不早于决策时刻，因此可用既有 GPU 配对轨迹逐局读取选中规则的实际结果，无需对对手反应做插值。这个验证没有让树模型在实车上发指令，也没有逐拍反复更换规则。

- 模型输入为局时、旧路线经过时间与剩余期限、是否回推、当前阶段、推送起始阶段、旧技能还有没有可行候选、对手可见标记、两条路线剩余的 |Δx| + |Δy| 分段和及差值。没有种子、对手标签、真实坐标、后续动作或赛果。可见标记可能来自上一帧。
- 每个候选规则以其胜负指示值减 lag 的胜负指示值为回归目标。保持 lag 的估计收益为零。同分优先保持。每个非基线组 96 棵树，深度上限 6，叶节点至少 12 个样本。训练时核对导出的纯 NumPy 预测与 sklearn 一致。五折按棋阵分组，先分棋阵再筛机会，避免同棋阵的不同对手或阵营泄漏。第一轮共 340 个可切换开局，折外新增 21 胜、损失 26 胜。
- [设计与指纹](results/mini_interrupt/design.json)在第二轮仿真启动前写入。第一轮固定和扰动种子分别始于 82100000、82200000，第二轮为 83100000、83200000。独立主比较为选择器对 lag。每个域内对整张棋阵配对重采样 16,384 次，区间为 95% 百分位区间。其余分组及规则对照均属探索性分析，未校正多重比较。复验更换棋阵，仍是同一个对手池。

### 独立结果

第二轮 367 局出现首次选择机会，82 局保持原版，83 局选 now，69 局选 twice，21 局选 third，60 局选 save，52 局选 lost。最终有 192 局实际改速。两轮均无失效局。两轮 15,360 次对抗包含八种规则，学习器从第二轮配对结果读取自身选择对应的完整轨迹，未重复计为额外比赛。

| 指标 | push 原路线执行 | 树模型选择规则 |
|---|---:|---:|
| 胜局 / 960 | 456 | 466 |
| 固定条件胜局 / 480 | 231 | 244 |
| 扰动条件胜局 / 480 | 225 | 222 |
| 无告警胜局 | 417 | 435 |
| 告警局 | 66 | 53 |
| 接近风险局 | 115 | 110 |
| 持续顶推 ≥600 ms | 21 | 20 |

新增 32 胜、损失 22 胜。胜率从 47.50% 到 48.54%，差值 +1.04 个百分点，95% 区间 [−0.73, +2.92]。无告警胜局差值 +1.88 个百分点，区间 [+0.10, +3.85]，属于辅助指标。固定条件的收益在扰动条件下没有保持。接近风险和持续顶推差值的区间均跨零。未证实稳定胜率收益。

[CPU 选择器](../rival_vision/interrupt_policy.py)已接到离线 `action_filter`，逐条核对 367 次输入和纯 NumPy 批量推理。用同一份模型在[两色合成双摄回放](../rival_vision/results/consumption/interrupt.json)运行真实 ONNX，白方选择保留原路线，红方没有机会。均未发底盘帧。没有验证实车摄像头、真实采样时间、抓地或对抗效果。

**下一项软件实验**　用决定前可得的控制信息预测换路后是否真的会改速。重点看两个候选的下一航点方向、第一次需要反向的轴和预计到达推棋位置的时间。两条路线起步方向相同的情况可先保留旧动作，接近分叉点再比较。训练样本要从该分叉点开始做配对，不能用赛后第一次实际改速的时间当作实时特征。

## 复核路径

[六份旧档审计](mini_arrival.md)发现旧计数包含首球之后的末拍送达。新 CSV 保留原 `changes`、`reversals` 便于复现。判断末次底层采样是否发生在有效物理步内，并据末拍开始前的累计计数得到 `delivered` 和 `turns`。如果命令和进球发生在同一 5 ms 步，先采样后进球，因此计入。换向统计的是任一轴目标变号的采样次数，不能当成轮胎真实制动次数。告警和 5 ms 接近、持续顶推指标沿用[原定义](mini_gmr.md)。

在项目根目录执行。第一组使用已有归档，对抗计分和树推理都无需 GPU。视觉的推理测试另需原本机 ONNX、字体与 OpenCV。

```powershell
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
& $py -B -m strategy_v2.mini_commit_score strategy_v2/results/mini_commit
& $py -B -m strategy_v2.mini_commit_learn strategy_v2/results/mini_interrupt check
& $py -B -m strategy_v2.mini_commit_motion strategy_v2/results/mini_commit_motion.json
& $py -B -m pytest -q -p no:cacheprovider strategy_v2/tests/test_mini_commit.py strategy_v2/tests/test_mini_commit_learn.py strategy_v2/tests/test_mini_commit_motion.py strategy_v2/tests/test_mini_arrival.py hardware_v3/coast/test_cover.py
& $py -B -m pytest -q -p no:cacheprovider rival_vision/test_commit_trace.py rival_vision/test_commit_playback.py rival_vision/test_interrupt_policy.py -k "not inference"
& $py -B -m pytest -q -p no:cacheprovider rival_vision/test_commit_trace.py rival_vision/test_commit_playback.py rival_vision/test_interrupt_policy.py -k inference
```

需要重跑时在原 Windows 环境下核查空闲显存和内存，按项目约定用单 CPU 受限进程依次执行。下面给出模块参数。两个输出目录须为新路径。训练用本机安装 scikit-learn 的 Anaconda Python，默认读取本项目锁定的第一轮归档。第二轮 `resume` 只适用于已有完整协议和通过文件摘要检查的批次。

```powershell
& $py -B -m strategy_v2.mini_commit tmp/commit --trim-self
& $py -B -m strategy_v2.mini_commit_score tmp/commit --save
& D:\Anaconda\python.exe -B -m strategy_v2.mini_commit_learn tmp/interrupt train
& $py -B -m strategy_v2.mini_commit_learn tmp/interrupt run
& $py -B -m strategy_v2.mini_commit_learn tmp/interrupt save
```
