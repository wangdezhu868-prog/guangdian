# 第 102 秒守门决策的 CPU 独立对照

**验证样本显示，收紧出击条件可以减少部分错误请求，现有证据仍不能证明车更会判断已经领先。** 原规则在 29 次验证触发中有 7 次实际领先。新规则拦了其中 3 次，另有 4 次仍会出击。同时拦掉了 5 次真正落后的机会。两个模型平均概率的最高类别把 7 个领先样本全部判成落后。保守门槛在其中 3 次拒绝执行，分类依然错误。

下面只报告 train 和 random 留出的阈值校准子集。**本表没有使用 verify 或 dr，也没有把常规赛平局算成金球胜利。** 正式独立胜率按下文命令另算。

## 测量结果

[模型和阈值记录](fit.json) · [常规赛成对复算](validation.json) · [冻结方案](plan.json) · [推理测量](bench.json)

|校准子集|例数|原 Flow 的领先 Brier|新均值的领先 Brier|原 Flow 的领先 AUC|新均值的领先 AUC|
|---|---:|---:|---:|---:|---:|
|全部|515|0.12388|0.11581|0.8985|0.9131|
|原规则允许出击|29|0.18137|0.19458|0.6234|0.5714|
|其中外部对手|24|0.16862|0.18132|0.6211|0.5368|

Brier 越低越好。全体验证上领先 Brier 减少 0.00808，按棋阵成对重抽的 95% 差值区间约 [−0.01541, −0.00073]。但策略真正会切换的 29 次里反而增加 0.01321，差值区间 [−0.02233, 0.04413]。全体落后 Brier 也从 0.11967 上升到 0.12330。两种模型均值的三分类正确率为 77.67%。原 Flow 使用两个独立 sigmoid，因此只分别比较领先和落后的二元概率指标。

|原触发组|原请求 / 新请求|实际领先时仍请求|实际落后时保留|实际平局时保留|
|---|---:|---:|---:|---:|
|全部 29 次|29 / 20|7 → 4|16 / 21|0 / 1|
|外部对手 24 次|24 / 17|5 → 3|14 / 18|0 / 1|

外部对手组旧 probe 和新统计门槛均为 4 场常规胜、4 场平局，原 read 与复跑 read 都是 5 胜 2 平。处于领先时出击不一定输，处于落后时守门也可能合理。最终判断依赖新棋阵上的共用金球胜率、风险、出击覆盖和重复对照差异。不能用这批 29 条既选门槛又声称泛化。

## 模型、隔离与阈值

- 在 [watch_data](../../../watch_data.py) 的相同起点、同棋阵和同分组上重建。两域共 128 个棋阵，各含 8 个外部对手和 2 个自博弈角色、两方视角。四种常规终局都有效才纳入。排除 17 条不完整历史。board % 5 非零的 102 棋阵共 2,028 条训练，余下 26 棋阵共 515 条校准。未在校准后重训。
- 使用 scikit-learn 1.6.1 的 [HistGradientBoostingClassifier](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) 和[正则多项逻辑回归](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html)。输入仅取 x，含当前 58 维和最近 6 秒、24 秒、已观测全程的摘要，以及靠近两门时的历史证据，合计 294 维。训练用 60、72、84、90、96、102 秒的前缀，最后一个时刻权重为 4，其他为 1。每个前缀只预测该时刻的落后、平、领先。真实比分只产生监督标签和事后指标，棋阵号、对手名、角色、未来命令、分支胜负均不进模型。stage 仅用于原有资格门控。
- 按[独立验证集调决策阈值](https://scikit-learn.org/1.6/modules/classification_threshold.html)的方法，测试 0、0.05 至 0.60 的固定网格。在原触发样本内要求至少保留 75% 实际落后案例，依次优先减少已领先请求、增加保留落后数、减少平局请求、取更高门槛。无解回退 0。本次冻结为 **0.25**。只在第 102 秒原 phase=8、对手新鲜、Flow 领先概率减落后概率 < −0.14 时考虑出击，且两个独立模型各自的落后概率减领先概率均须严格大于 0.25。均值只作概率对照。没有新开触发，也没有用终局赢局挑门槛。
- [审查程序](../../../watch_alt_data.py)独立复核校验和、分支乱序复原、四臂动作、健康状态、颜色视角与比分。分支数据只用于筛选是否完备及事后评价。训练脚本不依赖仿真和 Warp。推理只用 NumPy，权重 [weights.npz](weights.npz) 共 78,887 字节，无 pickle。原模型与展开树全量预测最大绝差约 4.45×10⁻¹⁶。515 条校准历史单条与批量动作完全一致，本机单条 P50/P95 约 0.239/0.353 ms，未测 Pi、相机或整车时延。

## 核验命令

从工程根目录运行。已冻结的文件不覆盖。普通核验只需 NumPy 和 pytest，推理不需 scikit-learn。

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_watch_alt.py
python -B -m strategy_v2.watch_alt_check validation --out validation_again.json
python -B -m strategy_v2.watch_alt_bench --out bench_again.json
```

在原始数据齐全的新目录重训可使用 Python 3.13.5、NumPy 2.1.3、scikit-learn 1.6.1。保持冻结计划与源文件一致。

```powershell
python -B -m strategy_v2.watch_alt_fit fit --out watch_alt_repeat
python -B -m strategy_v2.watch_alt_check validation --model watch_alt_repeat --out validation_repeat.json
```

**独立确认。** 待 verify、dr 的 design.json、manifest.json、data.npz 和对应 verify_gold.json、dr_gold.json、verify_plan.json、model/fit.json 都齐全后运行。无需重训。只读冻结数据。

```powershell
python -B -m strategy_v2.watch_alt_check confirm
```

输出 `strategy_v2/results/watch/alt/confirm.json`。主指标为 `both.primary.effects.stat_probe_win`，比较两个新域中原规则触发的外部对手，要求 read、probe、direct、repeat 四臂均有效。每一臂常规平局都连接该起点的同一份 PPO 金球。金球无效且该分支需要金球时排除，质量未决不算胜。第五臂不影响分母。自博弈另报常规结果。按域分层、棋阵为单位成对重抽 16,384 次，报告净增胜局、百分点和 95% 区间。仅当主指标下界大于 0 才支持胜率提高，其他对比作探索。另见 `stat_gru_win`、`repeat_read_win`、`worst_lower`、`worst_upper` 和 `both.triggered_status`。程序同时复核 GRU 存储概率和原 veto 规则的一致性，完整 ONNX 复算仍由主线 watch_report 执行。

## 纯 NumPy 旁路

```python
from strategy_v2.watch_alt import Conservative

observer = Conservative()
result = observer.propose(x, stage)
```

x 为 float32 的 (N,171,58)，取原 watch_live 时序和同一行序列。stage 为 N 个当前真实策略阶段编号。返回 status 各列依次为落后、平、领先，eligible 是原始资格，probe 为 0 或 1，veto 仅指原本可能出击却被拦下的行。丢失历史、阶段未确认或输入异常时保持原策略，不补零或重打时间戳。未接入主控制器，不输出电机指令。
