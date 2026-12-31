# 开局选法的比较协议

每种开局都是一套能自己打完常规赛和金球的车载策略。这里选择的是**本场用哪套策略**。候选是 direct、raid、scatter、wall 加上筛选集选出的 poach 和 intercept。筛选、拟合、固定强手和算法参数都只使用种子 8200–8207；最终测试局面为 9200–9219。所有战果来自同一局部视觉、固定航向和 Pymunk 后端下的完整实战模拟。

## 比赛结果与输入

金球后已分胜负的回报为胜 1、负 0。仍需称重的比赛记为“待称重”，用于选择和主排序的中性积分为 0.5。结果表同时列确胜与待称重率，可换算已知输率和实际胜率的上下界。Thompson Sampling 仅用已经判定的胜负更新，避免给待称重的局编造二元标签。

主对手池包含 direct、raid、scatter、wall，均匀加权，每类新棋阵双边换色。另做分布外测试，对手始终是 poach 或 intercept，所有选择器均沿用只拟合上述四个对手的训练结果。不同算法比较时用相同策略池、对手、起始棋阵和车色。对未实际发生的比赛程序拒绝插值。

## 七种选法

| 算法 | 开赛时读取的信息 | 上一局结束后如何更新 |
|---|---|---|
| 固定训练冠军 | 对四个对手的训练集平均中性积分 | 保持固定 |
| Nashpy minimax | 训练集六行、四列的中性积分矩阵；调用上游零和线性规划求解器 | 按冻结的最大最小化分布出战 |
| Nashpy fictitious play | 双方各自按照对方迄今采用各策略的频率选最佳回应。对预先冻结的零和矩阵运行上游 4096 轮，种子 11707，保存双方的经验出招分布与训练矩阵的最佳回应差距 | 按己方最终经验频率抽取战术。自博弈在离散策略矩阵内进行，次数不会增加物理仿真样本，也没有训练底层神经网络。[上游学习接口](https://nashpy.readthedocs.io/en/stable/how-to/use-fictitious-play.html) |
| MABWiser UCB1 | 用训练集里已选臂及其中性积分拟合，探索系数 α=1 | 只把本次选择的臂与其回报交给 `partial_fit` |
| MABWiser Thompson Sampling | 各臂在训练集中已判胜负的二元回报 | 已定胜负时做 Beta–Bernoulli 更新；质量未判时保留原后验 |
| 贝叶斯策略复用 | 对手类型先验均匀；每种“己方臂、对手类型”组合根据训练胜／待称重／负的计数建立似然，各项加 0.5 | 只根据己方上局选法与已公布的上局结果，按贝叶斯公式更新类型后验，再选后验期望中性积分最高的应对 |
| scikit-learn ExtraTrees | 第一次车载曝光的棋心、估计颜色价值、三条 300 mm 推带中的己方价值等；以当前布局对四类对手的平均回报为多输出训练目标 | 模型冻结，每盘重新看自己的开局第一帧 |

树模型只有八个独立训练布局、每布局两个方位，使用 128 棵树、最大深度 3、最小叶节点 3，未对测试集调参。杯赛对手可能只遇一次，因此对手身份在选法中不可见。对手类别只供评估器索引配对的历史战果；选择器调度函数只接收首帧树模型的选择，以及已结束比赛的赛果。

## 两种赛制问题

1. **首遇对手。** 对所有棋阵、车色和四个对手取等权平均。固定策略、贝叶斯首局、UCB 和树可精确评估。Nash 直接对混合策略概率求和，Thompson 以固定种子做 4096 次上游动作抽样。每个种子整组重抽，对相对于固定冠军的积分差给出区间。
2. **同一隐藏对手重复四盘。** 每次相遇随机打乱独立测试棋阵，四盘内无重复。每组头局车色取红白各一次，随后交替换边。每盘只公开己方本次选择及赛果给学习器。新的一组四盘重新初始化，不继承前一组知识。16 种打乱顺序只用于平衡赛程与抽样随机性；不会使物理对局样本量变大。单报第 1 盘和第 2–4 盘。若对手临时换战术，本协议的稳定对手假设会失效。

选择器依赖的开源实现可查 [MABWiser 官方接口](https://fidelity.github.io/mabwiser/api.html)、[Nashpy 零和线性规划](https://nashpy.readthedocs.io/en/stable/text-book/zero-sum-games.html) 和 [scikit-learn ExtraTrees](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html)。类型后验选择采用已有策略库和赛后信号的贝叶斯策略复用思路；本实验只用三项离散观察。[Rosman 等，Bayesian Policy Reuse](https://arxiv.org/abs/1505.00284)

复现命令为 `python -m win_lab.meta_algorithms`。先运行 `win_lab.league` 的 screen 与 confirm 两阶段生成真实棋局战果。指标与完整逐对手概率见 [meta_algorithms.json](results/meta_algorithms.json)。

同一对手连续比赛时可使用下面的接口。更换对手时新建 `Encounter`，无需再次拟合训练集。两次选法之间只提交当前这场已经宣布的结果。

```python
from win_lab.meta_algorithms import Encounter, fit_screen
from win_lab.tactics import make_controller

library = fit_screen()
encounter = Encounter(library, "bayes_response", seed=71)
policy = encounter.choose(first_onboard_observation, team="red")
controller = make_controller("red", policy)
# 实际行车时调用 controller.control(当帧观测)
encounter.finish("win")  # 也可填 "loss" 或 "mass_pending"
```
