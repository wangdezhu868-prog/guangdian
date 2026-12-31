# Mini 294 · 对手原意、改向和守门策略

[汇总与决策](results/stable294/复验报告.md) · [对抗回放](results/stable294/review.html) · [金球复验](results/g17/report.md) · [手推标定](../hardware_v3/push_fit/README.md)

## 先用 CPU 看一辆车

以下命令在解压后的根目录执行。包内已有 models，使用 Python 3.11、NumPy、ONNX Runtime 即可。便携版不需要训练环境。工程原目录的模型分散在不同批次里，在工程根目录直接执行验证脚本也可以，它会校验上一版压缩包后在临时目录组装模型。

```powershell
python -B -m strategy_v2.stable294_observe --team red --sample --out red_example.jsonl
python -B -m strategy_v2.stable294_observe --team white --sample --out white_example.jsonl
python -B -m strategy_v2.stable294_verify
python -B -m strategy_v2.stable294_routes_eval --check
python -B -m strategy_v2.stable294_sight --check
python -B -m strategy_v2.stable294_far --check
python -B -m strategy_v2.stable294_stress
python -B -m strategy_v2.stable294_check
python -B -m strategy_v2.stable294_tactics
python -B -m strategy_v2.stable294_swap_check
python -B strategy_v2/stable294_capacity.py --recount strategy_v2/results/stable294/capacity.npz --json
```

使用 [原始观测流约定](whole294_stream.py)，将 --sample 改为 --input 文件名即可。每条记录都要有同一启动时钟、设备、比赛、起点和来源标识。场地坐标以毫米计。先按真实到达顺序喂入位姿、相机与雷达，运动控制时钟从比赛计时产生。回放只写 JSONL，既不连接串口也不接管电机。新建输出文件名，避免覆盖历史采集。

[只读实现](stable294_live.py) 记录三个时间窗。102 秒沿用原有选择器，105 秒给出即时选择和 111 秒的暂定续招，111 秒按实际执行动作重新判断。未执行建议时，same_path 为假，不能用旧预案声称发生了反转。输入过期时返回继续，底层原有停机和缺帧机制仍有效。两次窗口之外仍使用原每 150 ms 的反馈控制。这套试验只改变最后 18 秒的战术决策，开局和中场沿用现有控制器。

| 记录 | 如何理解 |
| --- | --- |
| prior_direction 与 expected_opponent_xy_m | 在获得新一段观测之前，对对手最近 0.9 秒平均指令方向和当前位置的预测。方向是指令代理标签，不能直接读取对方的内部计划 |
| observed_opponent_xy_m | 本车最近观测。归一化至自家在左，x 从本门朝对门，y 以场地中线为零，单位 m |
| prediction | 继续、清对门、送己方棋三种选择，各预测 1.2、3、6 秒后的五类指令方向和相对继续时的改向概率 |
| flow_points | 本方出门、本方进门、对方出门、对方进门的期望分数。105 秒按后续三招分列，111 秒只剩当前一招 |
| frozen、proposal、recommended | 原控制器、网络自由选择、双模型筛选后建议。继续、清棋、送棋分别为 0、1、2。输出方向中的 defend 指朝对手自己的本门，attack 反向 |
| reason、min_edge、mean_change_in_alert | 两模型给出的最小配对收益差必须大于 0.025，平均预计风险不能升高。105 秒只在相同的后续继续动作下比。阈值衡量常规胜平积分差，不能直接当作胜率差 |
| q、tentative_111、changed | 整张 3×3 排序表、预案和实际修订。q 已含分流和风险成本，仅供排序 |

## 训练依据与变化

- 参考 [NeurIPS 2021 LIAM](https://proceedings.neurips.cc/paper_files/paper/2021/hash/a03caec56cd82478bf197475b48c05f9-Abstract.html) 和 [作者代码](https://github.com/uoe-agents/LIAM) 从本车局部历史估计对方行为。训练可用对手真实指令作监督，执行只给本车可见轨迹、棋子和自身动作历史。参照 [TCN 作者实现](https://github.com/locuslab/TCN)，用左填充和膨胀率 1、2、4、8、16 编码截至 102 秒每 3 秒采样的 35 帧，每帧 58 维。短窗版把这个分支置零，仍有上一段 GRU 和记忆中的实际动作。
- [ICML 2019 Social Influence](https://proceedings.mlr.press/v97/jaques19a.html) 用反事实行动比较其他智能体的行为。这里对同一仿真状态展开替代动作，学习继续和改招两种方向的 5×5 联合分布。各替代动作共享继续时的边缘分布，非对角线质量就是改向概率。没有把频繁改变对手方向直接当作赢棋奖励。
- 参考 [ICLR 2017 Direct Future Prediction](https://github.com/isl-org/DirectFuturePrediction) 分别预测测量量再排序。每个候选给出相对继续的五档常规积分变化、胜平负、双方进出分值、警报和改向时损失。排序使用配对收益减 0.15 倍警报概率，加 0.008 倍预期门区净分差，再减 0.15 倍三秒改向概率乘该条件下的预期损失。系数和两步选项是本项目实验设置。阈值回退借鉴 [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html) 的保留基线思路，没有理论安全改进保证。
- [双方分值树模型](results/both294/使用指南.md) 用开源 ExtraTrees 建立独立对照。另按 [policytree](https://github.com/grf-labs/policytree) 的多动作收益矩阵目标对本地二元条件穷举深度不超过二的树。已有每个候选的分支结果，直接比较配对积分，无需估计倾向得分。叶子至少 256 行，改动成本 0.025，警报成本 0.15。105 秒训练固定使用原来的 111 秒控制器。仅在历史八组非训练局拟合，用于解释和复验，不自动替换默认策略。

详见 [观测和标签](stable294_data.py)、[网络](stable294_net.py)、[选择器](stable294_policy.py)、[分组统计](stable294_metrics.py)、[树学习](stable294_tree.py) 和 [离门分析](stable294_tactics.py)。在原动作未选择的情况下，网络显示的另一条路线属于仿真反事实。真实比赛中只能观测执行的一条。

## 全程预测和远门估分

上面的 stable294_observe 命令同时输出路线和末段判断。只复算最后三个窗口时，可运行 stable294_live。整场统一接口是 [FullObserver](stable294_observe.py)。在复位/超时状态下，预测记录保留至停机前，观测断流后不以旧记忆补造新帧。传感器和控制参数没有被这些输出回写。

**早期至中场。** 参照 [CVPR 2020 CoverNet](https://arxiv.org/abs/1911.10298) 和 [nuScenes 官方开源实现](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/prediction/models/covernet.py) 预测完整候选轨迹。训练用 MiniBatchKMeans 对训练折 120,000 个相对位移向量聚类，63 个中心加静止路线。用三个时距的平均欧氏误差选标签。以本车历史 GRU 替代原图像骨干，辅以期望位置和区域占用损失。本地可见性的历史和未来都合格时才评分，验证不使用对手策略编号和仿真真值。终点只表达车位，不能保证中途无碰撞。

- [交互路线](results/stable294/routes/tracker.html) 可切换两域和八种对手。0 至 96 秒每 0.6 秒发起一次预测，最后一个预测终点为 102 秒。96 到 102 秒的十帧只作为未来位置记录。
- [单帧接口](stable294_routes.py) 的 route_forecasts 给出分布均值、概率最高的三条完整路线、各自原始概率、未来对方处在其门前区和威胁我方门区的概率。后两者由独立区域输出头计算。对方门前区取 x ≥ 2.08 m、|y| < 0.58 m，我方受威胁区取 x < 0.92 m、|y| < 0.54 m。没有当前位置时只返回 fresh 为假。
- [指标](results/stable294/routes/report.json) 中的 oracle3 为知道未来后在三条路线里挑最接近真值的一条，只说明候选覆盖能力。实时可用的是 expected 或 mode。每个观测时刻有三个相关终点，区间按棋阵整体抽样。

**末段对门。** 参照 [dlordinal 的有序分布损失](https://dlordinal.readthedocs.io/en/stable/_modules/dlordinal/losses/emd_loss.html)，结合累积分布平方误差、分类交叉熵与至少 4 分事件的二元交叉熵。训练仍只读历史九批，按棋阵编号分折。在发现远门可见性问题之后补做，属于探索性诊断。末段日志中的 opponent_gate 给出分数分布的第 10、50、90 百分位以及至少 4 分的概率，64 代表 64 分及以上。不要把这条概率当作相机实际认出的棋子。在真实车上对照远门实物标注再校准。

以下是完整工程的补充命令，分别在对应模型子目录为空时训练。数据依赖同上。已训练的包只需运行不带 fit 的验证命令。

```powershell
D:/Anaconda/python.exe -B -m strategy_v2.stable294_routes_data
& $py -B -m strategy_v2.stable294_routes_net lock
& $py -B -m strategy_v2.stable294_routes_net fit
& $py -B -m strategy_v2.stable294_routes_eval
& $py -B -m strategy_v2.stable294_routes
D:/Anaconda/python.exe -B -m strategy_v2.stable294_routeview --browser
& $py -B -m strategy_v2.stable294_sight
& $py -B -m strategy_v2.stable294_far_data
& $py -B -m strategy_v2.stable294_far_net
& $py -B -m strategy_v2.stable294_far
& $py -B -m strategy_v2.stable294_stress --collect
```

[换边兼容入口](stable294_swap_compat.py) 保持基础预测网络原 forward 调用，将战术选择独立绑定在 batch 接口。第一次小规模检测在开局时因两种网络同名退出，补丁和原始登记摘要写入 [修订记录](results/stable294/swap/amendment.json)。下方换边命令已采用修复后的入口，保留原有对照代码和冻结的模型。

## 重建实验

离线包供预测、复盘和统计复核。复训需要完整工程、早期九批原始 .npz、旧权重和 GPU 环境。在保留历史资料的独立工程副本中使用全新的 results/stable294 输出目录。已经登记的文件有防覆盖检查，不要在原成果目录重新创建锁文件。以下顺序给出常规赛从历史档到盲测的执行过程，旧对手和 both294、G11 等历史模型保持冻结。

```powershell
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
& $py -B -m strategy_v2.stable294_data
& $py -B -m strategy_v2.stable294_net lock
& $py -B -m strategy_v2.stable294_trial lock
& $py -B -m strategy_v2.stable294_net history
& $py -B -m strategy_v2.stable294_net short
& $py -B -m strategy_v2.stable294_eval lock
& $py -B -m strategy_v2.stable294_tree
& $py -B -m strategy_v2.stable294_swap lock
foreach ($tag in 'fixed','noise') {
    & $py -B -m strategy_v2.stable294_trial "gold-$tag"
    & $py -B -m strategy_v2.stable294_trial "play-$tag"
    & $py -B -m strategy_v2.stable294_eval $tag
    & $py -B -m strategy_v2.stable294_tactics $tag
}
& $py -B -m strategy_v2.stable294_eval final
& $py -B -m strategy_v2.stable294_tactics
& $py -B -m strategy_v2.stable294_swap_compat smoke
& $py -B -m strategy_v2.stable294_swap_check smoke
& $py -B -m strategy_v2.stable294_swap_compat run
& $py -B -m strategy_v2.stable294_swap_check
& $py -B -m strategy_v2.stable294_check
& $py -B -m strategy_v2.stable294_verify
D:/Anaconda/python.exe -B -m strategy_v2.stable294_frames final --browser
```

常规赛另有 [采集设计](results/stable294/design.json) 和 [候选清单](results/stable294/comparison.json)。双方同场换位使用 [独立登记](results/stable294/swap/plan.json)。这些归档带计时与摘要，重新训练可能得到不同的权重和耗时。已有权重的单车复验更适合检验代码和设备间的一致性。

### 金球独立复验

G16 的 [研究设计](results/g16/README.md) 与 [稳定性检查](results/g16/stability.md) 保留探索过程。G17 固定 G11 视觉决策，在 48 个新布局的每个起点都完整运行两遍原 PPO 和两遍视觉。原档中的 G17 已经有计划和预检，可以在本地复查。新实验需要独立输出路径。两个金球包的单车文件说明分别见 [G16](results/g16/PORTABLE.md) 和 [G17](results/g17/PORTABLE.md)，请单独解压对应子包后执行各自 smoke.py。

```powershell
& $py -B -u -m strategy_v2.g16_run --collect --patch strategy_v2.stable294_engine:install
& $py -B -u -m strategy_v2.g16_review --browser
& $py -B -u -m strategy_v2.g17_run --prepare
& $py -B -u -m strategy_v2.g17_run --collect
& $py -B -u -m strategy_v2.g17_review --browser
& $py -B -u -m strategy_v2.g17_package --check
```

### 物理复核

[上游 MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 的 [确定性选项](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html#determinism) 依赖具体版本。此处锁定 mujoco-warp 4.0.1、mujoco 4.0.1、warp-lang 1.17.0 并校验源文件。本机此版的两个排序函数体仍是占位。原生全量选项一次申请约 15.03 GB 临时显存，超过这台 8 GB 设备容量。此车有 100 个自由度，当前版本也不接受在这个规模使用稠密路线。

实际盲测都在新进程中、首次创建 arena 之前调用 [专用安装入口](stable294_engine.py)。使用上游掩码 2，局部设置 11 是项目内部实验编号。将每一接触的四行作为整体，按几何编号、接触点和距离确定约束顺序，重映射稀疏偏移和地址。力按顺序累加，单路接触雅可比，每个世界一组 Hessian，保留 Newton 完整重建。外部包、车体和判分规则不变。原始接触队列仍可乱序，辅助压力汇总可有末位误差。代码只为当前 Mini 的稀疏金字塔接触模型验证过，不外推到别的车、平台或求解器。

```powershell
& $py -B -m strategy_v2.stable294_micro 0 0 2 3
& $py -B -m strategy_v2.stable294_micro 11 2
& $py -B -m strategy_v2.stable294_bench 11 2
& $py -B -m strategy_v2.stable294_equiv
& $py -B -m strategy_v2.stable294_capacity --self-test
& $py -B -m strategy_v2.stable294_capacity --scope complete --json
```

原生对照与改造后对照分别编译接触核。单步交叉验证独立重组稀疏雅可比和接触力，用 float64 复算 Jᵀf。详见 [物理差异](results/stable294/physics.json) 和 [重复轨迹](results/stable294/sparse_11/2.json)。健康检查必须另做，能重复的错误依然是错误。

### 常规平局迁移和传感器

[原定平局试验](results/stable294_gold/README.md) 保持常规分支和共享加赛布阵不变，重新执行两种加赛控制器，并逐局核对原 PPO。登记过的工程用以下命令。前两组专用入口均需在独立进程运行。防护核用于未来的专用场景验证，未追溯替换原始结果。

```powershell
& $py -B -m strategy_v2.stable294_guarded --probe
& $py -B -m strategy_v2.stable294_gold collect
& $py -B -m strategy_v2.stable294_gold final
& $py -B -m strategy_v2.stable294_gold_view --browser
& $py -B -m strategy_v2.stable294_gold_alias --full
```

相机远距离辨字另见 [原始像素校正与模板一致性试验](../hardware_v3/far_gate/VISION.md)。安装和观测源归一化先看 [外设说明](../hardware_v3/electronics/README.md)。实拍图和模型预测之间没有自动回写。

### 实车试验顺序

先确认 Mini 麦轮版底板孔距、轮组全行程、总外廓和质量，再装板。首印采用 [手推件及标靶](../hardware_v3/push_fit/README.md)，配合 [航向记录](../hardware_v3/heading_io/README.md) 分离偏航和板端侧滑。上车前确认双侧坐标、时钟、掉帧停车及真实制动距离。无需为了这轮试验升高底盘，保持可见、开放的滑推面。所有车端功能均限离线和旁路验证。
