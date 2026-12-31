# 绕行时，最后一次对手定位距今多久

要查更早的候选搜索环节，请用 `--trace-plan` 记录[金球冲刺路线与对手占位](plan_evidence.md)。它包含本页的路线记录。

**同步画面中的缓存会掩盖定位年龄。** 本机使用同一段合成双摄图像和真实 CPU ONNX 推理，固定处理时间 75 ms。四组均在观察模式运行。测试逐拍核对图像会话摘要、相机时间、位姿时间、棋子输入、动作名、速度请求、预览门控和帧内容。相同时差的两组结果中，后三类动作输出始终相同。画面没有触发局部绕行，这组数据只能核对时间和输入。

| 前摄领先 | 金球时钟 | 新定位次数 | 没有新画面却再次当成可见的次数 | 连续三拍的模型年龄，ms |
|---|---|---:|---:|---|
| 0 ms | [原路径](results/consumption/route_sync_audit.json) | 10 | 2 | 0、0、150 |
| 0 ms | [按曝光计时](results/consumption/route_clock_audit.json) | 10 | 0 | 250、400、550 |
| 20 ms | [原路径](results/consumption/route_stock_audit.json) | 0 | 0 | 无有效定位 |
| 20 ms | [按曝光计时](results/consumption/route_replay_audit.json) | 10 | 0 | 270、420、570 |

原路径在前摄提前时记录了 10 次 `gold_unsynced`。按曝光计时组沿用已有 `--timed-gold`，同时修正缓存有效期、分摄像头时间和速度输入。不能把整组差异归给单一改动。[按本机时钟投递的独立片段](results/consumption/route_probe_audit.json)里，金球原路径有两次旧定位的曝光年龄分别为 304.26 和 459.41 ms，模型年龄均为 0。调度会随设备负载变化，实车需要重测。

用 `python -B -m pytest -q -p no:cacheprovider rival_vision/test_route_archive.py` 重新核对五份原始记录和摘要。原始 JSON 与对应的审核结果同目录，文件名去掉 `_audit` 即可。下面第一条回放命令中，切换 `--timed-gold` 和 `--demo-front-lead-ms 0` 或 `20` 即可复现实验组合。每次选一个未占用的输出文件。

主网络记录器改用模块级代理。正常返回和异常退出后都会释放临时会话引用，无需等待循环垃圾回收。此前 Windows 混合测试进程的原生访问异常尚未定位，不能据此判定已修复。

在[双摄录像回放](closed_loop.md)或[合成线程演示](live_shadow.md)加 `--trace-route`，车端观察则传 `LiveShadow(..., trace_route=True)`。该选项自动包含[实际策略前向记录](policy_trace.md)。默认关闭，旧记录仍可用原工具复核，缺少路线输入的记录不能事后补造。跟踪输入、推理次数和策略输出不变，额外复制数组会增加少量处理开销，按实测时钟运行时可能影响调度。

## 本机复现

从项目根目录执行。每行启动独立进程，避免在加载 Warp 的进程内运行 ONNX。选用空闲输出路径。第一组把前摄曝光提前 20 ms，图像处理用固定 75 ms。第二组使用同时曝光的合成画面与旧金球输入路径，便于检查断流时的缓存。两组均不访问设备。

```powershell
python -B -m pytest -q -p no:cacheprovider rival_vision/test_route_evidence.py -k "not inference"
python -B -m pytest -q -p no:cacheprovider rival_vision/test_route_evidence.py -k inference
python -B -m rival_vision.closed_loop --demo --alternate-chess --timed-gold --trace-route --demo-front-lead-ms 20 --latency-ms 75 --out tmp/route_replay.json
python -B -m rival_vision.route_evidence tmp/route_replay.json --out tmp/route_audit.json
python -B -m rival_vision.live_probe tmp/route_probe.json --alternate-chess --trace-route --phase-ms 50
python -B -m rival_vision.route_evidence tmp/route_probe.json --probe --out tmp/route_probe_audit.json
```

## 逐拍复核

[离线工具](route_evidence.py)先用 [reaction](reaction.md)核对交付、实际消费、时钟与重置。每个 `calls` 条目对应一次确实进入策略的调用。停机和未消费的定位不算调用，晚完成的结果标记 `late`。用 `tick_ns` 回查实际记录。

| 问题 | 证据 |
|---|---|
| 当前画面有确认吗 | `visual_evidence=confirmed` 表示这次首次消费的双摄组带有来自同组的有效定位，`unconfirmed` 表示有新组但无同组确认，`no_new_pair` 表示没有新组。未确认不能证明目标不在视野。即使已确认，目标也可能在曝光后移动。 |
| 什么时间看见的 | `last_fix` 保存本段策略最近一次消费的定位曝光、就绪与投递时间，`fix_age_ms` 从参与定位的最后一次曝光算到拍起点。恢复会清空历史。常规赛延期消费的较早定位可能使 `new_fix=true` 且新画面未确认。 |
| 是否只用了记忆 | `executor_seen` 来自 `car_v2[6]`。旧金球模式可能在无新相机组时重复输入缓存，标为 `cached_seen`。比较 `model_age_ms` 与 `fix_age_ms` 可发现内部年龄被重置。原始定位、滤波估计及速度分列保存。 |
| 网络和执行器的记忆有什么差别 | `actor_obs` 是 ONNX 实际输入的第 22 至 26 项，含有效位与归一化位置、速度。无前向则为空。复用便携版观测构建器核验。网络记忆上限 1.8 秒，执行器 `local_memory_valid` 上限 1.5 秒，均取模型年龄并严格小于上限。 |
| 对手在哪里 | `segment` 使用执行后已经跳过到达点的当前段。沿场地坐标，自车至目标的单位方向为 (u,v)，`along_mm` 沿 (u,v)，`cross_mm` 沿 (−v,u)。`segment_distance_mm` 为对手估计中心到有限线段的距离，不能直接当作两车间隙。无活跃段或无估计时，相应字段为空。 |

## 怎样判断可能的误绕

复核只固定这一拍已提交的路线。以全新的 [SkillLibraryCPU](../strategy_v2/portable/skills.py) 实例从当前路点执行一次，禁止切换并排除到期与卡滞。局部绕行分支会缩短路线期限，由此重现 `local_detour`。它不覆盖此前因对手位置排除的候选路线。录像的 `request_matches_local` 还会核对最终请求，外层守门等规则可能覆盖局部速度。在线观察不导出速度，这一项为空。

`detours_without_pair_confirmation` 计数只用于定位缺少本拍确认的样本，无法据此认定避让错误。若有独立俯拍轨迹，给单局 Pi 在线记录加 `--reference`。格式与时钟校验沿用[轨迹评测](shadow_eval.md)，需匹配设备启动、局号和 CLOCK_BOOTTIME。只在决策时刻有有效参考时，才将参考位置代入相同路线的局部检查。无覆盖则留空，参考从不传回策略。

```powershell
python -B -m rival_vision.route_evidence tmp/pi_shadow.json --reference tmp/rival_reference.csv --out tmp/pi_route_audit.json
```

`detour_only_with_estimate` 表示只按估计位置会绕，`detour_only_with_reference` 表示只按参考位置会绕。两者只比较同一时刻、同一己方位置与路线下的执行器判断，无法证明实际碰撞、实车传输或胜率变化。`--probe` 仅接受同曝光合成线程样例的解析轨迹，不能用于实拍。离线录像缺少与独立参考绑定的启动和局号，限定为无参考检查。
