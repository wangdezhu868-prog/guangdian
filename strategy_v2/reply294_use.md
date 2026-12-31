# Mini 294 的对手反应预测与临场改招

[本轮结果](results/reply294/复验报告.md) · [最后 18 秒逐局复盘](results/reply294/review.html) · [金球换线](results/g15/report.md) · [以往整场回放](results/whole294/review.html) · [传感器字段](whole294_stream.md)

## 从哪里开始

在项目里直接双击两份 HTML 可离线查看结果。也可以将 `strategy_v2/results/reply294/mini294_response_lab.zip` 解到独立目录，在解压根目录运行下列命令。请用较新的 Chrome 或 Edge，页面需要内置的 gzip 解压能力。数据本身内嵌，不会联网。复盘页左边选原策略、右边选反应规划，先点 105 秒，再点 108、111、114 秒。改选“修订后翻胜”或“修订后失胜”，左边自动切到照原计划。下方表格始终来自反应规划自己的父状态。

包内普通电脑推理需要 NumPy 和 onnxruntime，重计比赛结果只需 NumPy。建议在独立的 Python 3.11 或 3.12 环境复核。模型随包解压到根目录 models，原项目的默认部署目录未替换。不要在含原项目文件的目录上解压覆盖。

```powershell
python -B -m strategy_v2.reply294_check
python -B -m strategy_v2.reply294_sensitivity --check
python -B -m strategy_v2.reply294_duel_check
python -B -m strategy_v2.reply294_flip_check
python -B -m strategy_v2.reply294_worth_eval
python -B -m strategy_v2.reply294_drift
python -B -m strategy_v2.reply294_bounds
python -B -m strategy_v2.reply294_verify
python -B -m strategy_v2.reply294_live --team red --sample --out red_trial.jsonl
python -B -m strategy_v2.reply294_live --team white --sample --out white_trial.jsonl
```

最后两条命令需要新的输出文件名。实测日志用 `--input observations.jsonl` 替换 `--sample`。参照[四路时序](whole294_stream.md)传入相机棋图、定位、雷达和控制时钟。缺数据会停用当前决策。严禁将赛后真值、对手控制指令、场外俯视录像或金球分支结果录成车载观测。

`ReplyPolicy` 使用 observe 模式，只记录建议。102、105、111 秒窗口分别检查，未执行换招时执行码仍为 0。第 111 秒只有 `same_path=true` 才能解读预案修改。逻辑是按实际已执行的动作预测下一步，不能把未执行的假设拼成一条真实行驶路线。车上接口没有打开串口、切换比赛配置或控制轮子。上车前仍需测整链路延迟、航向、制动与推板接触。

## 三次决策怎么串起来

1. 第 102 秒用原选择器决定延续、试探、直清。试探根据当下对手位置落到侧翼、逼回防或清门技能。麦轮四面平推，策略不需要故意旋转车身。
2. 第 105 秒预测对手在三种情况下的反应，分别是我方延续原反馈、清对方门、向己方门送棋。先验只看 96 至 102 秒的 11 帧和已做动作。再对比最近 3 秒的 11 帧与 32 条棋子轨迹。输出未来 1.2、3、6 秒的五类指令，3、6 秒车心及相对延续的变化。每类指令按截至对应时点的 6 条指令均值归类，包含停、回防、进攻、上移、下移。
3. 在同一父状态评估 3×3 个后续动作组合。树模型一行一个估值，反应网络每个组合一个估值，两者等权。净值按常规胜 1、平 0.5、负 0 计算差值，再扣新增预警概率的 0.15 倍。先取每行最高值，超过延续行 0.025 才换招。行内按同样差额暂定末招。第 111 秒的先验采用 102 至 105 秒和两次已执行动作，新观测用 108 至 111 秒。只在实到状态重选一次。对手定位失效或年龄达到 0.45 秒时不激活新动作。
4. 第 111 秒之后没有第四次宏观决策。底层继续每 150 毫秒选速度并更新技能。棋图和对手轨迹来自观测，仿真训练监督用的是同一局面分叉的指令、轨迹、静止比分与预警。方向改变和车心向门移动是两种标签。对手可能机械避碰或重新选路线，无法靠这些信号证实心理意图。

## 对照与出处

- [ToMnet，ICML 2018](https://proceedings.mlr.press/v80/rabinowitz18a.html) 及 [LIAM 开源实现](https://github.com/uoe-agents/LIAM) 提供从历史和局部信息推断其他参与者行为的思路。工程采用两路 GRU 与棋子特征，旧窗口独立形成位置和方向先验。打乱新观测后先验应保持不变。
- [Trajectron++ 的代码](https://github.com/StanfordASL/Trajectron-plus-plus) 支持按自车动作条件预测。[Social Influence，ICML 2019](https://proceedings.mlr.press/v97/jaques19a.html) 和 [PyMARL 中的 COMA](https://github.com/oxwhirl/pymarl) 提供反事实比较思路。此处用同父物理展开监督联合方向分布和位置差，没有复刻这些模型全部步骤，也没有将诱导对手改向本身当成得分。
- 额外对照使用 [scikit-learn ExtraTreesRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html)。两阶段回报沿用项目中[批量拟合选招](reserve_backward.py)。金球价值探索借鉴 [Barreto 等人的后继特征](https://arxiv.org/abs/1606.05312) 对奖励分解的思路，单独估计换招造成的常规平局概率差，再乘以本局金球胜率相对 0.5 的差量。假定给定前缀后不同末段动作共用金球概率，这项近似只作事后分析。
- 神经网络全模型与盲对照分别进行双种子训练。盲对照同时遮蔽早期历史和反应表征，并移除对手辅助损失。直接估值与条件混合共享反应特征，二者的差仅检验读出层。树与网络的平均属于项目集成。所有新增规则和列出的论文启发都有区别，未经独立成功验证的选项不并入原实战方案。

## 原项目的复现实验顺序

在含原始物理场、旧档案和权重的项目副本执行。为避免误覆盖，先使用没有 reply294 结果目录的干净副本。现有项目请直接运行上面的复核命令。训练过程的精确哈希依赖软件版本、GPU 与随机性。旧项目自带 GPU 虚拟环境，scikit-learn 1.6.1 使用本机 Anaconda，分支物理按顺序占用同一张 GPU。

```powershell
$gpu = ".\.venv-strategy-gpu\Scripts\python.exe"
$cpu = "D:\Anaconda\python.exe"
function Invoke-ReactionExperiment([string]$module,[string]$task) {
  $argList = @("-B","-u","-m","strategy_v2.$module")
  if ($task) { $argList += $task }
  & $gpu @argList
  if ($LASTEXITCODE -ne 0) { throw $module }
}
Invoke-ReactionExperiment reply294_trial lock
Invoke-ReactionExperiment reply294_data
Invoke-ReactionExperiment reply294_net freeze
Invoke-ReactionExperiment reply294_net full
Invoke-ReactionExperiment reply294_net blind
& $cpu -B -m strategy_v2.reply294_tree
Invoke-ReactionExperiment reply294_eval freeze
foreach ($tag in "fixed","noise") {
  Invoke-ReactionExperiment reply294_trial "gold-$tag"
  Invoke-ReactionExperiment reply294_trial "play-$tag"
  Invoke-ReactionExperiment reply294_eval $tag
  Invoke-ReactionExperiment reply294_frames $tag
}
Invoke-ReactionExperiment reply294_eval final
Invoke-ReactionExperiment reply294_frames final
Invoke-ReactionExperiment reply294_verify
Invoke-ReactionExperiment reply294_sensitivity
Invoke-ReactionExperiment reply294_duel lock
Invoke-ReactionExperiment reply294_duel smoke
Invoke-ReactionExperiment reply294_duel_check smoke
Invoke-ReactionExperiment reply294_duel run
Invoke-ReactionExperiment reply294_duel_check
Invoke-ReactionExperiment reply294_flip lock
Invoke-ReactionExperiment reply294_flip run
Invoke-ReactionExperiment reply294_flip_check
& $cpu -B -m strategy_v2.reply294_draw fit
& $cpu -B -m strategy_v2.reply294_draw export
& $cpu -B -m strategy_v2.reply294_draw_check
Invoke-ReactionExperiment reply294_worth labels
& $cpu -B -m strategy_v2.reply294_worth train
Invoke-ReactionExperiment reply294_worth evidence
Invoke-ReactionExperiment reply294_worth_eval
```

G15 使用另一批金球起点，见[金球专项方案](results/g15/README.md)。本轮全包包含压缩裁判记录、策略输出、双车轨迹和模型，可复算统计并执行推理。大体积的历史训练张量、原始分支物理与厂商固件只在原项目中保留。包内继承的旧文档和历史模型用于追溯，请以本轮报告为准。
