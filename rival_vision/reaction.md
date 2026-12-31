# 从对手定位到速度预览的逐拍复核

[在线合成记录](results/consumption/reaction_probe.json) · [错峰无动力回放](results/consumption/reaction_playback.json)。在后者的金球片段中，策略用过 10 次对手新定位。9 次对应决策曾通过检查，速度向量均与上次成功通过的相同，1 次受阻。两种节拍均通过的 9 次中，即检查提前量的中位数为 29.508 ms。这组记录没有证明发生了针对对手的新动作。

用 [reaction.py](reaction.py) 查看一条对手新定位何时可用、是否进入策略，以及那次决策的速度在两种发送节拍下何时具备通过检查的条件。程序只读已有记录，不加载检测或策略模型，不连接相机、串口或底盘。门控结果来自离线预览，不能证明真实发包、底盘执行或定位造成了动作变化。

## 复核现有合成记录

在项目根目录使用已有策略 Python 环境，选择新的输出路径。

```powershell
python -B -m pytest -q -p no:cacheprovider rival_vision/test_reaction.py
python -B -m rival_vision.reaction rival_vision/results/consumption/playback.json --out tmp/reaction_playback.json
python -B -m rival_vision.reaction rival_vision/results/consumption/probe.json --out tmp/reaction_probe.json
```

输入可以是一局或多局。只接受 `policy_trace_version=1`，旧日志缺少首次使用证据，不能用收到图像的时刻替代。输出记录输入文件 SHA-256。每局独立核对，不跨记录匹配时钟。

- [无动力回放](closed_loop.md)同时有 `heartbeat` 和 `heartbeat_ready` 两条轨迹。前者每 40 ms 检查，后者在决策完成时也检查。工具复核逐帧任务、交付顺序、原始曝光、首次消费、每个候选时刻的最新决策来源与门控状态。若检查时刻正好等于预览时刻，通过后的车体速度必须与该拍预览帧解码一致。其他时刻可能使用更新的航向，存档没有完整反馈帧，无法独立重做门控。
- [在线观察](live_shadow.md)只有跟踪和策略调用记录，输出 `scope=shadow_no_gates`、`schedules={}`。不能将 [probe.json](results/consumption/probe.json) 的策略耗时补入 [playback.json](results/consumption/playback.json) 的门控。两者独立运行，前者两路同时曝光，后者前摄早 20 ms。

## 首次定位没有带来新速度的例子

下表直接取自上述合成回放的金球逐拍记录，时刻在同一个回放时钟内，单位为毫秒。开局为 1000 ms。

| 时刻 | 记录 |
|---:|---|
| 1180 | 前摄拍到对手，后摄在 1200 曝光。这次定位使用前摄时间 |
| 1200 | 上一组图像已经让策略请求沿场地 X 正向 0.65 m/s，此时尚无经确认的对手定位 |
| 1296.3639 | 这次定位随帧对处理完毕 |
| 1350 | 交付并首次进入策略。场地速度请求与前一拍相同 |
| 1350.2637 | 本拍完成。完成即查方案通过，车体向前预览速度为 298 mm/s |
| 1360 | 周期检查方案首次通过，同为 298 mm/s |
| 1440 | 周期检查因旧反馈阻断该决策 |

前面的周期检查在 1240 ms 已经给出过 298 mm/s，之后因反馈过期而归零。因此 1360 ms 相对紧邻上一时隙确实有变化，相对上一次成功检查则完全相同。这个例子只能说明同源首次通过门控相差 9.7363 ms。无法据此断定车辆提前看懂对手，或因此加快换向。

## 看哪些字段

每条 `events` 都代表一个**已交付**的新定位。曝光、处理可用、交付、策略首次使用和该拍完成分别是 `exposure_ns`、`ready_ns`、`delivered_ns`、`used_ns`、`done_ns`。首次使用取实际进入策略的决策拍起点，日志没有记录函数内读取变量的精确时刻。缺失或已被覆盖的上游检测不在此分母里。交付后从未使用的定位仍列为 `not_used`。第一次交付与第一次使用对应的曝光单独列出。

策略每次调用可以只更新记忆、路线或技能执行。现有日志没有逐拍网络前向事件，因此统一标为 `network_forward=unrecorded`。即使源码中有隔拍更新，恢复和重置会改变相位，不能只靠决策序号推断调用。`request_changed` 对照上一次按时进入并完成策略的场地速度请求。第一次、超时或缺少速度记录时为空。

每个已使用定位按 `origin == used_ns` 分别查两条门控轨迹。后续其他决策的结果不算作本次变化。车体向量三项是向前和向左速度（mm/s）以及逆时针角速度（mrad/s）。

| 字段 | 含义 |
|---|---|
| `first_gate_ns`、`first_status` | 同源第一次检查的时刻和结果，可能未通过 |
| `first_ok_ns`、`first_nonzero_ns` | 第一次通过、第一次通过且向量非零。通过与真正运动仍有区别 |
| `first_block_ns`、`block_reason` | 同源第一次受阻的时刻和原因，也可能发生在通过之后 |
| `first_slot_change_ns`、`first_slot_change_status` | 相对紧邻上一时隙的首个向量变化，含阻断归零与恢复 |
| `first_changed_ok_ns` | 同源第一次相对上一次成功检查向量不同的通过时刻。可能含航向修正 |
| `outcome` | 改变、未改变、缺先前成功向量、全程受阻、被更新决策覆盖、结束前无机会，六类互斥 |

`schedules` 中各方案分别给出全部已使用定位的分类和仅成功样本的曝光至首次通过耗时。两种方案都有成功检查时，才按相同定位配对计算 `periodic_minus_ready_ms`，正数表示完成即查更早。核对 `both_ok`、分类计数和未使用数，避免只保留成功样本。

做抖动测试可读 `calls`，保留原顺序、是否有新图和新定位、是否超时。耗时取该决策拍的起止差，包含接口和调度开销。固定延迟回放没有计入实际策略耗时，因此 `duration_ms` 和 `call_ms` 留空。在线和实测回放仍需区分主机、轮次和工作负载。现有合成短片每局仅十余次策略调用，不能估计树莓派长期尾延迟。若要检验真实动作，需独立记录同钟决策来源、首次写出、底盘反馈和外部车体运动。
