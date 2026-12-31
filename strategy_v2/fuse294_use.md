# Mini 294 · 训练、复盘和车端接入

[总报告](results/fuse294/复验报告.md) · [末段预判研究](results/fuse294/对局研究.md) · [可直接操作的复盘](results/fuse294/review.html) · [金球接口](results/g18/PORTABLE.md) · [台架装配](../hardware_v3/hq_mount/README.md)

## 先跑单车

从工程或解压包根目录运行。轻量包 mini294_pilot.zip 需要 Python 3.11、NumPy、ONNX Runtime，含单车模型和金球子包。完整实验包另有统计脚本、留出样本、对抗复盘、硬件 CAD、原有视觉模型。工程根目录运行时，如果没有独立的 models，程序先核验上一轮压缩包，再把车端模型临时解压。无需重训。

```powershell
python -B -m strategy_v2.pilot294 --team red --sample --out red.jsonl
python -B -m strategy_v2.pilot294 --team white --sample --out white.jsonl
python -B -m strategy_v2.pilot294_check
```

输出文件必须是新文件。接入实采日志时将 --sample 换成 --input 路径。仅处理[规定格式的观测流](whole294_stream.py)。定位、棋子和对手轨迹均须换算为场地毫米坐标，按到达顺序处理，纳秒时间来源、局号和设备启动标识一致。棋盘目标检测器的输出要先做内外参校正和轨迹关联，不能把像素或原始图片直接传入。自家门沿坐标变换放在左侧，向右指向对门。方向标签来自对手速度指令，不代表主观想法。

| 记录 | 含义 |
| --- | --- |
| route_forecasts | 从开局到 96 秒，每 0.6 秒更新一次 1.2、3、6 秒路线预测，新鲜度失效不补画 |
| early | 36、60、90 秒。11 帧局部数据覆盖最近 6 秒，加自身 16 维战术记忆。给出原路、直攻、诱离、逼回防、逼回后换翼的比较 |
| on_continue / p_turn | 原路的未来方向分布和替代走法引起方向改变的概率 |
| p_occupy_only_after / p_vacant_only_after | 同时刻只有改招后对手才在或不在门前。早中盘的门前区取 x ≥ 2.08 m、绝对横距 < 0.58 m |
| delta_margin | 换招后相对继续的 1.2、3、6、9.6 秒净分差变化预测。与终局胜率分开核验 |
| windows | 102 秒由原策略判断是否介入，105 秒给出两步预案，111 秒沿实际发生的分支重算 |
| counterfactual | 末段三种走法的改向、守门、诱回和诱离概率。末段守门区更窄，x > 2.18 m、绝对横距 ≤ 0.38 m |
| frozen / mean_gate / recommended | 原有决策、上轮双模型平均收益筛选和三模型融合建议。上车对照保持只读 |
| executed / same_path | executed 为 0 表示未执行额外建议。走到另一路时 same_path 为假，不能把旧预案和不同分支上的结果当作一次改判 |
| missed / early_missing / stops | 缺窗、早中盘缺窗和停机输出。中断时不能用补帧重建建议。测试只验证软件层 |

金球从独立的初始状态重开。用 [G18 单车子包](results/g18/g18_cpu.zip) 和 [调用约定](results/g18/PORTABLE.md) 单独查询，3.0 秒已有介入机会却否决时保持 PPO，只有首个机会尚未出现才可在 3.6 秒再次查询。常规赛日志不会冒充加赛输入。各接口均不连接电机。

## 如何复算已完成结果

```powershell
python -B -m strategy_v2.fuse294_audit
python -B -m strategy_v2.fuse294_verify
python -B -m strategy_v2.fuse294_policy
python -B -m strategy_v2.pilot294_check
```

使用轻量包时只需最后一条。完整离线包中的复算使用已归档的逐分支结算、预报、阵营和对照路径，可核对胜局、预警、平局处理和棋阵重抽区间。原始物理步、训练标签和仿真环境只在完整工程中保留。CPU 单车复算不含实物标定和执行时延。不要把离线包当成完整的训练工程。

## 依据和改动

1. [NeurIPS 2021 LIAM](https://proceedings.neurips.cc/paper_files/paper/2021/hash/a03caec56cd82478bf197475b48c05f9-Abstract.html) 与[作者实现](https://github.com/uoe-agents/LIAM)启发了训练时用对手指令监督、部署时只输入本车局部轨迹的设计。本项目的 GRU 观察本车可知的棋群、双方车位变化和己方技能状态。
2. [ICML 2019 Social Influence](https://proceedings.mlr.press/v97/jaques19a.html) 比较替代动作对其他智能体行为的影响。这里由 MuJoCo Warp 从同一全状态展开多条实际物理分支，训练共享原路边缘分布与各分支的条件概率。对角线之外的概率质量对应改向，门区变化用二元联合分布另算。没有给改向次数正奖励。
3. [ICLR 2017 Direct Future Prediction](https://github.com/isl-org/DirectFuturePrediction) 提供直接预测未来测量值的思路。这里预测净分差和预警，再将 36、60、90 秒的干预放回整场闭环检验。
4. 末段以 [NeurIPS 2021 RTDL](https://github.com/yandex-research/rtdl-revisiting-models) 的数值特征残差块为参考。三组随机初值、共享场景编码、逐动作条件头，修正原配对收益和预警。新增路线特征来自 [CoverNet 参考实现](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/prediction/models/covernet.py) 改造的上一轮轨迹模型。只对已到达的预测终点计算误差。
5. 早中盘的保守选择借鉴 [ICML 2018 TD3](https://proceedings.mlr.press/v80/fujimoto18a.html) 与 [NeurIPS 2021 EDAC](https://github.com/snu-mllab/EDAC) 的多估计器保守取值。使用三个独立监督回归器的最小 9.6 秒净分增量，并要求平均预警概率不升。本任务没有照搬它们的连续控制训练或梯度多样性正则。比较组采用 [scikit-learn ExtraTrees](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/ensemble/_forest.py)。
6. [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 使用项目已核验的 [stable294_guarded](stable294_guarded.py) 新进程入口，仅适用于对应的 294 mm 模型、版本、容量和稀疏接触布局。核与原配置在磁盘上没有被替换。原有姿态、视觉、碰撞、阻挡和故障限制均保留。不能把仿真算力等同上车处理能力。

## 重新训练与采集顺序

以下只在保留既有依赖的独立工程副本内执行，使用未生成过的新输出目录。脚本会拒绝覆盖部分既有封存记录。不要删除原工程中的结果。GPU 工作者须单独起进程，不能在同一进程里先加载旧的物理补丁。下面给出本机环境和依赖顺序。同一阶段的训练与采集可以独立排队，必须在读取新对局结果之前封存策略。

```powershell
$gpu = '.\.venv-strategy-gpu\Scripts\python.exe'
$cpu = 'D:/Anaconda/python.exe'
& $gpu -B -m strategy_v2.fuse294_trial lock
& $gpu -B -m strategy_v2.fuse294_fields
& $gpu -B -m strategy_v2.fuse294_net lock
& $gpu -B -m strategy_v2.fuse294_net local
& $gpu -B -m strategy_v2.fuse294_net fused
& $gpu -B -m strategy_v2.fuse294_eval lock
& $cpu -B -m strategy_v2.fuse294_optics train
foreach ($domain in 'fixed','noise') {
    & $gpu -B -m strategy_v2.fuse294_trial "gold-$domain"
    & $gpu -B -m strategy_v2.fuse294_trial "play-$domain"
    & $gpu -B -m strategy_v2.fuse294_eval $domain
}
& $gpu -B -m strategy_v2.fuse294_eval final
& $gpu -B -m strategy_v2.fuse294_view
& $cpu -B -m strategy_v2.fuse294_view_check
& $gpu -B -m strategy_v2.fuse294_optics eval
& $gpu -B -m strategy_v2.fuse294_audit
& $gpu -B -m strategy_v2.fuse294_verify
& $gpu -B -m strategy_v2.early294_trial lock
& $gpu -B -m strategy_v2.anticipate294_net lock
& $gpu -B -m strategy_v2.shift294_trial plan
& $gpu -B -m strategy_v2.early294_trial run
& $cpu -B -m strategy_v2.early294_fit
& $cpu -B -m strategy_v2.early294_windows
& $gpu -B -m strategy_v2.anticipate294_net fit
& $gpu -B -m strategy_v2.anticipate294_review
& $gpu -B -m strategy_v2.pilot294_check
& $gpu -B -m strategy_v2.shift294_trial all
```

金球模型和自博弈另见 [G18 训练与预登记](results/g18/README.md)。金球组件已训练并封存时，用 g18_run collect、g18_run final 执行专项。整场迁移使用 fuse294_gold collect、fuse294_gold final 和 fuse294_gold_view --browser。真实设备首次跑请先读[底盘与孔位测量](../hardware_v3/README.md)和[外设安全检查](../hardware_v3/electronics/README.md)。本车保持原厂 Mini 麦轮参考轮廓，孔位待测。

## 第 2 轮早中盘与双门估分

第一版 GRU 在外部 1,152 个短窗只选择延续和逼回。后续在相同数据上把延续净增量固定为零，另外训练四个主动动作的独立增量输出，借鉴 [ICML 2016 Dueling Network Architectures](https://proceedings.mlr.press/v48/wangf16.html) 将公共状态值与各动作优势拆开。可对照 [TorchRL 中的 Dueling 网络示例](https://docs.pytorch.org/rl/stable/tutorials/coding_dqn.html)。这里监督的是仿真分支的未来净分，使用训练时可以观察到的对手实际指令和门区变化，未训练 DQN。见[实现](duel294.py)。

完整组和消融组各有三组初值。blind 组保留已有对手位置、速度、局部局势等输入，将新增的预测分布对估值头的输入和相应辅助损失置零。两组按各自的验证损失选轮次。车端不会把 blind 中没有监督的概率输出当作预测。此消融只能说明整套改动的效果。早中盘 40 个训练阵里用 34 个拟合、6 个选轮次，24 个旧留出阵已看过，分招模型在其上的短窗数值只作探索。整场另用新阵和固定的物理协议，见[部署对照](results/duel294/deployment/review.md)。

在完整离线包中，运行以下命令可核查分招接口与整场回放。轻量单车包保留首版 GRU。调用 duel294_live.predict(x, plan, "dueling") 查询候选动作，输入和首版完全相同。用 outputs 取得原路方向、共同及条件分布、预警和净分差。先检查时钟和跟踪有效性，封装在 pilot294.preview 的窗口检查可作参考。决策时传入 float32 的 N×11×58 本车局部历史与 N×16 本车战术状态。predict 在跟踪失效时返回延续，该值没有停车权限，停车仍由故障层独立判断。

```powershell
python -B -m strategy_v2.duel294_live
python -B -m strategy_v2.path294_check --data
python -B -m strategy_v2.path294_entry
python -B -m strategy_v2.fuse294_veto_eval --replay
python -B -m strategy_v2.fuse294_contact check
```

[整场三路回放](results/fuse294/paths.html) 可按物理条件、结果、首次请求及是否诱回、诱离筛选。点“本局链接”可以回到这个起点。36、60、90 秒的请求触发原有 9.6 秒七速度避碰，底层根据反馈可立即退出或换动作。102 秒请求分延续、试探、直攻。105 和 111 秒才分延续、清对门、送棋。回放每 0.6 秒记录一帧，事件统计用原始 0.15 秒数据。表中的净分差增量为候选与原策略在各时点的净分差之差，终局按棋子静止后计算。

[双门估分](bank294.py) 沿用 stable294_far_net 对累计概率分布的监督，在 105 秒分别预测本门与对门 0 到 64 分的分布。用七批历史棋阵的 15,923 个可用状态，按阵号模 5 留出验证组。训练不含 reply294、stable294 和 fuse294 的对手测试批次。下游估值树用前两批拟合，在已看过的 fuse294 上复核。结果是观察性比较。无历史组去除时间窗序列，只保留末帧局部信号、同刻棋子和战术状态。估分取离散中位数，门槛诊断详见[复算代码](bank294_eval.py)。

以下命令仅适用于有原始物理轨迹和训练数据的完整工程副本。先执行上一节，制定试验和保存模型均在观察新对局之前完成。浏览器检查另需 Playwright 和本机 Edge。

```powershell
& $gpu -B -m strategy_v2.duel294 lock
& $gpu -B -m strategy_v2.duel294 train
& $gpu -B -m strategy_v2.duel294_live
& $gpu -B -m strategy_v2.duel294_trial plan
& $gpu -B -m strategy_v2.path294_entry lock
& $gpu -B -m strategy_v2.duel294_trial all
& $gpu -B -m strategy_v2.bank294 lock
& $gpu -B -m strategy_v2.bank294 fit
& $cpu -B -m strategy_v2.bank294_eval
& $gpu -B -m strategy_v2.path294_credit shift
& $gpu -B -m strategy_v2.path294_credit duel
& $gpu -B -m strategy_v2.path294
& $gpu -B -m strategy_v2.path294_entry
& $cpu -B -m strategy_v2.path294_check
```

credit.json 按首次分歧时刻对齐，active 表示至少一次主动请求。margin 的八项依次对应首次请求后 1.2、3、6、9.6 秒，下一个大决策窗，102 秒，120 秒和静止结算。最后一个阶段不含金球，金球影响单报为 gold_effect。未请求组没有首次干预，分差始终为零。contrasts 中 short 和 final 的 pp 为分数，net 为总分除以 100。win 的 pp 为百分点。先按分歧后的结果筛选再统计，只能用于找案例。

[金球换线反馈和决策树](results/fuse294_gold/反馈与否决.md)单独列出成本定义、输入时序和复算。path294_entry 读取已验收的完整回放，每个起点只取一条真实展开，不拼接路径。首次开发时在 GPU 对局已启动、汇总前锁定 36 秒规则，复跑命令将它移到启动前。

