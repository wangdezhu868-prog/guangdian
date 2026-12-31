# 对手定位后，策略主网络究竟有没有运行

[固定时钟记录](results/consumption/traced.json)的[独立复核](results/consumption/traced_audit.json)中，常规 13 次调用对应 7 次前向，金球 16 次调用对应 9 次前向。金球使用的 10 次新定位中，4 次在同一决策内运行了前向，2 次此后才运行，4 次等到下一次前向时又有了更新的对手位置。不能把最后 4 次逐一算作对那次定位的单独响应。

[本机按时投递的合成演示](results/consumption/paced.json)及[复核记录](results/consumption/paced_audit.json)中，常规 12 次调用、6 次前向，金球 15 次调用、8 次前向。两种时钟试验独立，均无实际发包。改变输入后的动作比较见[同画面干预](paired_fix.md)。

[记录器](policy_trace.py)默认关闭。开启后，只观察常规赛 BR2 或金球 PPO 的主策略网络、技能执行和请求变化。定位、识棋、对手预测及其他辅助网络不在统计内。沿用单决策线程，每次调用结束或异常退出后恢复实例方法。没有额外推理，不改输入、模型和速度请求。记录有计时开销，真实线程排队与决策相位可能随之变化。

## 本地复核

项目根目录执行，选用空闲输出路径。第一组固定图像处理延迟，适合检查动作一致性。第二组在本机按时投递合成图像，实测线程调度。两个演示均不访问硬件。

```powershell
python -B -m pytest -q -p no:cacheprovider rival_vision/test_policy_trace.py rival_vision/test_reaction.py
python -B -m rival_vision.closed_loop --demo --alternate-chess --timed-gold --trace-policy --demo-front-lead-ms 20 --latency-ms 75 --out tmp/trace_replay.json
python -B -m rival_vision.reaction tmp/trace_replay.json --out tmp/trace_audit.json
python -B -m rival_vision.live_probe tmp/trace_probe.json --alternate-chess --timed-gold --trace-policy --phase-ms 50
python -B -m rival_vision.reaction tmp/trace_probe.json --out tmp/trace_probe_audit.json
```

真实录像沿用[回放参数](closed_loop.md)，加 `--trace-policy`。[在线观察](live_shadow.md)则用 `LiveShadow(..., trace_policy=True)`。保持观察模式，不发送指令。按相同输入、时序和模型复算时，测试会逐拍核对开启前后的请求、预览帧和两套门控记录。

## 如何读一拍

新记录带 `policy_execution_version=1`。原记录仍可用 [reaction](reaction.md) 审计，网络前向标为 `unrecorded`。不要用拍号奇偶补造调用。

| 字段 | 证据 |
|---|---|
| `policy_execution` | 为空表示本拍未进入策略。对象内的 `epoch` 在恢复或重置时递增，`call` 是该段内从零开始的调用序号 |
| `forward` | 记录实际同步调用 ONNX Runtime 会话的起止时间、策略头返回的候选技能和切换建议。为空表示这一拍没有调用主策略头 |
| `forward.opponent_memory_valid` | 网络本次输入的对手记忆有效位 `obs[22]`。是否新定位另看 `policy_use.fix` |
| `selected_skill`、`reused_selection` | 仲裁前保留的候选技能，以及是否未运行主网络而沿用上一拍候选 |
| `execute` | 仲裁后送入执行器的技能和切换标志、执行前后技能。技能使用计数递增记为 `committed`，同技能未重新提交记为 `continued`。重新提交同一技能仍可能更换路线 |
| `execute.gold_blitz_feasible` | 当拍候选路线是否可行。车端的[技能库](../strategy_v2/portable/skills.py)没有保留胜出棋子的跟踪槽，不能据此确定物理棋编号 |
| `request_changed` | 同段相邻策略调用的最终场地速度请求是否变化。首拍为空。迟到的请求仍须由外层抑制。是否通过门控另查回放中的同源门控记录 |

在线 `observer_ns` 使用与曝光相同的时钟。离线 `local_offset_ns` 使用本地单调钟，起点是本拍记录器入口，不能加到录像时刻上推算真实执行时间。固定延迟回放也保留实际推理相对耗时。

审计输出的 `execution_summary.fixes_by_forward` 按新定位第一次进入策略的拍次分类。`same_call` 表示同拍主网络运行，`later_call` 表示同一段内后来才运行，`later_with_new_fix` 表示后来前向时已有更新的定位。`reset_before_forward` 和 `not_observed_before_end` 分别表示先重置或到片尾仍没看到。前向时序、候选变化和门控通过只能说明先后关系，无法单独证明策略因为这条定位而换速。
