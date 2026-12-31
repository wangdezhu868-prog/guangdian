# 金球冲刺的候选路线为何消失，旧路线是否仍在执行

继续对照[仅放宽推棋段的 CPU 回放](../strategy_v2/mini_push.md)及[独立 GPU 对抗](../strategy_v2/mini_plan.md)。下文的反事实移除占位仅用于解释搜索，实际运行的 CPU 试验仍保留对手、进场检查和执行层避让。

**白方的 16 次策略调用中，10 号冲刺仅有 2 次找到路线。离线移除对手占位后，16 次都能找到。** 重新检查多出的 14 条最佳路线，全部在第 3 段，即实际推棋段，遇到对手估计位置。红方的冲刺方向相反，16 次搜索的最佳路线和内部评分均未因移除占位而改变。

| 同一段合成双摄输入 | 有效对手估计 | 原始搜索可行 | 仅移除占位后可行 | 实际沿用 10 号旧路线 |
|---|---:|---:|---:|---:|
| [白方记录](results/consumption/plan_white.json)及[逐拍复核](results/consumption/plan_white_audit.json) | 14/16 | 2/16 | 16/16 | 0 |
| [红方记录](results/consumption/plan_red.json)及[逐拍复核](results/consumption/plan_red_audit.json) | 14/16 | 16/16 | 16/16 | 0 |

例如白方第 0.30 秒，对手定位距曝光 100 ms，估计车心约为 (2339, 871) mm。去掉占位后，最佳推段从 (923.5, 999.9) 延伸至 (2586.5, 999.9) mm。加回对手就会挡住这条推段。此拍尚未进行新一轮网络前向，但候选搜索已更新。

两队 16 次调用的活跃技能始终都是 0 号。白方有 12 次提议 9 号，执行器仍沿用 0 号。两队均未触发局部绕行，样本中没有正在执行的 10 号路线，无法据此判定 10 号过期航点在实战中的频率，也没有检查 0 号旧路是否继续受阻。这里的分母是同一静态棋阵下的策略调用次数，每方 16 拍，均未发送底盘帧。

给[双摄录像回放](closed_loop.md)或 [live_probe](live_shadow.md) 加 `--trace-plan`，在线观察用 `LiveShadow(..., golden=True, trace_plan=True)`。默认关闭。它包含[实际网络前向](policy_trace.md)和[当前路线](route_evidence.md)两级记录。额外的规划输入只在金球阶段采集，旧归档不补造。记录器在同一实例的 `evaluate` 和 `execute` 前后复制数组，不增加在线推理或搜索。复制有开销，实测时钟下调度可能改变。

## 可复现的带棋演示

从工程根目录运行，使用新的输出路径。每行一个独立进程，避免同时加载 Warp 和 ONNX。演示复用[后摄 14 棋和前摄对手的合成图](paired_fix.md)，依赖本机 `C:/Windows/Fonts/simfang.ttf`。使用真实检测器、金球 PPO 和按曝光时间更新的对手估计，图像处理延迟固定为 75 ms。无相机和串口访问。白方的门在前方，后方棋子回推时会朝对手所在方向移动。红方的门在后方。每一方只在各自同一拍内做对照。

```powershell
python -B -m rival_vision.plan_record --team white --out tmp/plan_white.json
python -B -m rival_vision.plan_evidence tmp/plan_white.json --out tmp/plan_white_audit.json
python -B -m rival_vision.plan_record --team red --out tmp/plan_red.json
python -B -m rival_vision.plan_evidence tmp/plan_red.json --out tmp/plan_red_audit.json
python -B -m pytest -q -p no:cacheprovider rival_vision/test_plan_evidence.py -k archived_search
python -B -m pytest -q -p no:cacheprovider rival_vision/test_plan_evidence.py -k "not inference"
python -B -m pytest -q -p no:cacheprovider rival_vision/test_plan_evidence.py -k inference
```

单独运行 `-k archived_search` 即可核对两份归档的 SHA-256、共同的图像会话摘要和逐拍 CPU 复算结果，无需重跑检测器和 PPO。实拍用相同的 `plan_evidence` 命令读取已启用记录的录像回放结果或在线观察 JSON。包含多局的列表只复核金球局。输出附输入文件摘要，不覆写已有结果。

## 如何核对一拍

1. 按 `tick_ns` 和 `epoch` 找到原记录的 `policy_execution.plan`。其中有整张 32 槽棋子记忆、摘要、车位、对手滤波状态及相对局时。`active_belief_slots` 是通过搜索前置过滤的记忆槽下标，不代表物理棋子编号，也不表示每一枚都适合冲刺。
2. `evaluated` 是搜索刚结束时的 10 号最佳候选。`best` 和 `chosen` 分别为执行前的 10 号和最终提议的技能候选。不可行时为空，防止误读上一次搜索留在数组中的旧路线。`before`、`after` 记录提交前后实际路线、路点序号、期限和卡滞状态。
3. [离线审计](plan_evidence.py)先检查曝光、消费和策略调用证据，再按重置分段使用原 [SkillLibraryCPU](../strategy_v2/portable/skills.py) 逐拍复算搜索与提交。复算必须重现原有候选和路点状态。若更换了规划库、仲裁改写了候选或输入不完整，将拒绝比较。
4. 用独立的 CPU 搜索实例，仅将本拍 `opp_kin[0]` 设为库中表示无效的 −1。保留图像、己车位置、棋子记忆、摘要、时钟和上游对手信息的历史影响。只对比 10 号 `gold_blitz`。不重新调用网络，不让对照路线进入下一拍，不使用场地真值。

| 关注项 | 字段和解释 |
|---|---|
| 规划是否受阻 | `recorded_best` 与 `without_opponent` 对照。仅后一项可行时，`difference=only_without_opponent`。两者均可行才报告去掉占位后的分数增量。分数来自技能内部排序，不能直接当比赛得分。 |
| 受阻位置 | `blocked_segments` 把无占位时的最佳路线放回原始对手估计检查。`remaining_blitz_blocked_segments` 从当前车心检查实际剩余路线。0 至 2 是接近段，3 是推棋段，沿用原库 318、315 mm 的方形占位判断。空列表代表未阻挡，空值表示缺有效对手或对应路线。 |
| 沿用的旧路是否仍合适 | `carried_blitz` 表示仍跟随上次提交的冲刺路点。`carried_without_current_candidate` 表示本拍搜索已经找不到可行 10 号。`carried_with_blocked_segment` 表示按本拍占位检查旧路有受阻段。 |
| 是否真的超时 | 原库给整条路线设期限。`previous_blitz_deadline_passed` 看执行前旧期限，`carried_past_deadline` 只统计过期后仍实际沿用。`waypoint_differs` 对比当前目标和本拍强制重新提交最佳 10 号后跳过已到达点的目标，`push_segment_differs` 对比推棋段。候选变化本身不能证明超过期限。 |
| 实际操作 | `forward`、`selected_skill`、`proposed_skill`、`active_skill` 分别标记是否前向、网络选择或复用、执行器收到的提议、实际技能。局部避让 `local_detour` 与整条路线的占位检查分列，超时未采纳的调用标为 `late`。 |

两张合成视图分别渲染，后摄棋列静止，自车位置也固定。连续命中不能当独立局数。该实验只检查同拍搜索与路线的关系，无法估计执行新计划后的碰撞、入门率或胜率。
