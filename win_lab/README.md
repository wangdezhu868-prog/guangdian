# 四面推棋的胜负实验

本机 RTX 4060 另完成了 48 场全场对抗及 20 次金球加赛，持续清对方门并择机回送赢 30 场，5 局常规赛对毫米级门线误差敏感。[GPU 对抗成绩及复现方法](GPU.md)

比较的目标是赢下整场比赛。采用 300 × 300 mm 固定航向方车，四个面均可贴地平推，每次控制都由各自的局部观察驱动。常规赛只在终场结算己色在己门的有效棋，分数相同则重新布棋比首球。只要称重质量未知，必须把未分胜负的金球单列。规则出处和推板贴墙的三个反例见[文献与规则](文献与规则.md)。

## 四种实际动作

| 回放名称 | 车在做什么 | 怎样检验 |
|---|---|---|
| `poach` | 从侧面侦察对方门区，找到有效得分棋后横推出门。暂时没有清门目标时，仍有自己的送棋路线。 | 让同一批对手去抢棋、先打散或清门，比较正式胜负。 |
| `intercept` | 对准对手门前走廊中的高价值棋带，用侧板把整片棋推出进门方向。 | 看对手能否改走别的棋带，或利用我们放弃的进攻机会。 |
| `sweep` | 一条带扫完就换下一条，把混合棋堆反复送到上下长边，避开已在己门计分的棋。 | 同时记录赢了几盘、终场长边有几枚棋。 |
| `lock` | 根据最近看到的门区估计分差。领先时优先把对方高价值棋压向长边，落后时寻找清门机会。 | 同时检查估计的领先状态与裁判结算状态是否一致。 |

所有动作都以棋、供推板入位的位置或观察位置为目标。偶发相撞和相互卡住按参考细则处理；主动反复撞击或持续顶推属于裁判可处罚的行为。[动作实现](tactics.py) · [RoboCup TIGERs 的截球、封线与分层控制](https://www.tigers-mannheim.de/about-us/software/)

想看“真的把棋全推到边上会怎样”，可以把回放拖到 **119.1 秒**。此时 32 枚棋都在距某面墙一枚棋直径的范围内。120 秒时仍有 30 枚靠边，双方常规赛为 0 比 0。重摆后的金球由红方拿下，整场扫边的白方落败。[全盘靠边实例，种子 8200](results/全盘靠边实例.html)

## 分三层比较决策算法

1. **赛前选打法。** 每个候选在相同棋阵、相同阵营和相同对手下都有对应赛果，因此可以用已完成的比赛公平比较固定打法、Nash 混合策略、UCB1、极端随机树和贝叶斯对手识别。首次交手与同一对手多局后的适应分别统计。训练和确认使用互不重叠的棋阵。[Nashpy 零和线性规划](https://github.com/drvinceknight/Nashpy/blob/main/src/nashpy/game.py) · [MABWiser](https://github.com/fidelity/mabwiser)
2. **赛中选推带。** 在同样的候选中比较几何快选、对手各种回应取平均、对手选择最不利回应三种准则。在首次获得足够开局观测和残局窗口内，后两种用 Pymunk 对我方与对手动作做组合推演。只从本车已见棋位建立局面。控制器记录各分支估值，能回查为了防哪一种回应放弃了哪一推。[搜索实现](search_policy.py)
3. **剩三十秒选打法。** 用 90 秒时本车估计的领先、持平、落后三档，做一次有限时域动作价值回推。训练集对每个末段动作分别跑到常规赛结束，必要时加赛，把胜、负和待称重作为终端结果。在每个估计状态下选择训练预期胜负积分最高的动作。每次比较都核验四个分支在切换前的棋子位置、车位、速度与观测分差完全相同。离线统计另存裁判当时的真实分差。[末段实现](endgame.py) · [McMillen 与 Veloso 的限时对抗研究](https://www.cs.cmu.edu/~mmv/papers/08dars-colin.pdf) · [MDPtoolbox 的有限时域回推实现](https://github.com/sawcordwell/pymdptoolbox/blob/master/src/mdptoolbox/mdp.py)

机器人对抗里也有直接使用深度强化学习的实车案例。Haarnoja 等在《Science Robotics》的一对一足球实验中先练单项技能，再用自博弈把技能组合起来。对四面推车，可以把经标定的送棋、侧推和清门作为底层动作，再训练上层选择器。本文的成绩来自下列实际运行的比赛与选择器，未训练端到端的车轮控制网络。[作者论文页](https://deepmind.google/research/publications/31284/) · [作者的实验说明和视频](https://sites.google.com/view/op3-soccer)

## 各项实验得到什么结果

**常规赛优先验证持续清门。** 在 20 个独立棋阵、双方换边的确认集中，它对四种固定对手共 106 胜 54 负；同一批对手下，首步打散为 85 胜 75 负。清门相对打散高 13.1 个百分点，按棋阵配对的 95% 区间为 +5.0 至 +22.5。连续扫长边能让许多棋靠墙，但在筛选的 64 个视角里常规赛 0 胜、49 平、15 负。筛选、确认和低摩擦压力三阶段共 1,520 盘常规赛。[主联赛与墙边计数](results/战术联赛结果.md) · [双方视角回放](results/扫边对清门.html)

| 想解决的问题 | 实验回答 | 数据与回放 |
| --- | --- | --- |
| 赛前用哪种选择器 | 七种选法复用同一批对局。首次遇到四类已建模对手时，固定清门、UCB1 和贝叶斯最佳回应均得 66.2% 积分；固定清门首次遇到两类未建模对手时为 56.2%。 | [赛前选择器报告](results/meta_results.md) |
| 推之前要不要算对手回应 | 112 盘实验中，几何投影、回应取均值、回应取最坏值对同一固定对手池分别赢 15/32、16/32、15/32。两种搜索直接交手各赢 8 盘；单次约半秒的桌面搜索尚未表现出稳定胜率优势。 | [推带搜索、时延和失败局](search_results/搜索实验.md) |
| 还剩 30 秒如何选择 | 第 90 秒实际领先时，清门和连续推边均赢 17/24，继续抢棋赢 14/24；实际持平时直接抢棋赢 12/18，实际落后时清门赢 11/22。基于车载估计的切换表总计赢 36/64，固定清门赢 37/64。 | [末段对照与比分误判](末段实验.md) |
| 相机识别能否驱动整场 | 同一种子下，以连续清门执红对中场截取执白。CPU 与 RTX 4060 各做 480 次 YOLO11n 推理，常规赛分别为 5 比 14 和 0 比 0。GPU 的单次检测中位数 11.77 ms，P95 为 15.95 ms。同一批 384 枚棋的两套后端验证均正确判分 347 枚。 | [CPU 常规赛](results/neural/neural_match.json) · [GPU 常规赛](results/neural_gpu/neural_match.html) · [同阵识别](results/neural_gpu/camera.json) |
| 能否用 GPU 学末段动作 | 用 PyTorch 在 RTX 4060 上训练 100 参数的动作价值网络。用车载估计分差预测四个动作的胜算，40 组训练局面，64 组留出局面，最终 34 胜 30 负。相同局面固定清门为 37 胜 27 负。 | [GPU 权重与逐局核验](results/gpu_value.json) · [训练实现](gpu_value.py) |

上述对抗按模拟时钟推进，没有把决策或识别占用的实际时间计入净比赛时间。像素闭环的 120 秒比赛循环在 GPU 测试中实际用时 10.78 秒。CPU 测试与多进程联赛同时运行，实际用时 291.58 秒，两次运行的机器负载不同。识别延迟和闭环胜率应分别核验。[观测与实验条件](results/实验设计.md) · [GPU 计时](results/neural_gpu/neural_match.json)

## 本机复现

从工程根目录运行。默认的 `local` 回放允许在裁判、红车和白车视角之间切换。画面中的比分供读者核查，控制器只接收所选观测模型给本车的输入。

```powershell
python replay.py --red sweep --white poach --view local --seed 9200 --output win_lab/results/扫边对清门.html
python replay.py --red minimax --white intercept --view local --seed 14500 --output win_lab/results/搜索对截线.html
python -m win_lab.league --phase all --workers 6
python -m win_lab.report_league
python -m win_lab.meta_algorithms
python -m win_lab.search_eval --first 14500 --seeds 8 --workers 3
python -m win_lab.search_eval --audit --first 14800 --seeds 8
python -m win_lab.endgame --fit-seeds 20 --test-seeds 32 --workers 6
python neural_match.py --device cpu --red poach --white intercept --seed 9200 --threads 2 --out win_lab/results/neural
& '.\.venv-gpu\Scripts\python.exe' neural_match.py --device cuda --red poach --white intercept --seed 9200 --out win_lab/results/neural_gpu
& '.\.venv-gpu\Scripts\python.exe' -m win_lab.gpu_value
```

主联赛用带噪声的局部观测模型，像素闭环赛用合成的四面相机画面实际调用 YOLO11n，两者都使用理想化的定位或导航输入。硬件到位后，速度、带载横移、推板和棋子的摩擦，以及相机对门区的可见性，是当前胜率能否转移到实车的关键条件。[实验设计及赛制](results/实验设计.md) · [视觉系统](../vision_net/README.md)
