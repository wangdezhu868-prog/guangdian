# 把一次决策与多次心跳分开

在已有的被动记录器上增加一次 policy 回调，记录进入策略与调用返回的同钟时间。每次 tx 使用该次决策原始起始时间和实际消费的帧号。首发和保活重发共用同一决策时间。未使用新图可留空，不能把最近抵达的图当成策略已读取。示例见[俯拍与回调](README.md)。只记录已经发生的写出，不接串口、不开车。

```powershell
python -B -m hardware_v3.stop.dispatch trial/body.jsonl --out trial/dispatch.json
python -B -m pytest -q -p no:cacheprovider hardware_v3/stop/test_dispatch.py
```

- first_write_age_ms 从进入策略到主机首次写出返回，一次决策只算一次。first_after_ready_ms 从策略返回算起，缺少 policy 记录则为空。exposure_to_first_ms 只计算能关联到曝光的帧。区间以前发出的旧决策不参与这三项。
- all_write_age_ms 包含保活重发，说明发出的指令已有多旧。repeats 记录同一决策在分析段内多次写出的额外次数。首次发出零速也算一次写出，另按首发是否为零分组。统计时间单位为 ms，P95 用向上取整的经验分位次序。
- no_write_before_newer 表示有 policy 回调、更新的决策已有写出，但未找到本条写出。要用完整 policy 回调日志解释。只有片尾仍未找到的部分归 unresolved_at_end。没有 policy 流时这两项留空。
- gaps_ge120 为相邻写出间隔达到 120 ms 的次数。nonzero_age_ge220_at_write_return 是主机写出返回时年龄达到 220 ms 的非零指令数。nonzero_reverted_origin 记录原决策时间倒退。nonzero_older_than_latest_ready_at_write_return 也可能由写出期间刚好完成下一个决策引起。以上均为主机侧诊断，不能确认 MCU 收到字节、触发了断流保护或车辆已经刹停。
- 记录器增加对决策时间和帧号的关联检查。手动停机、独立断能等独立事件不要伪装成一次策略决策。旧回调日志可继续使用。

[空载四向模型](../brake_fit/identify.md)在有完整输入时按实际发包事件比较决策后 150、300 ms 的地面位移。是否允许任何实车动作仍由原有安全流程决定。
