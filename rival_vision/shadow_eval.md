# 双摄对手轨迹离线评估

## 先检查延迟

即使没有独立定位真值，也可以单独统计曝光至决策结束的各段耗时。把下例的输入换成在线记录的 shadow.json 即可。模式只审计日志，不发送指令，不评价位置精度或召回。

```powershell
python -B -m rival_vision.shadow_eval rival_vision/results/live_probe.json --timing-only --out tmp/observer_timing.json
```

| stages_ms 字段 | 起点与终点 |
|---|---|
| capture_to_start | 较早一路曝光至处理线程取帧，包含双路配对、等待位姿和排队 |
| process | 取帧至视觉结果可用，含去畸变、识棋、跟踪和发布 |
| capture_to_ready | 较早一路曝光至结果可用。旧日志缺 begin_ns 时只报合计，不拆前两段 |
| ready_to_tick | 视觉结果可用至决策线程接收 |
| fresh_policy / all_policy | 有新图交付的拍 / 全部决策拍，含前置检查失败，从本拍开始到观察记录完成 |
| capture_to_done | 较早一路曝光至交付所在拍的结束，含等待与处理 |

顶层 `stages_ms` 沿用历史交付口径。需要实际进入策略的样本时，查 [policy_usage](live_shadow.md#区分交付与策略使用)。其 `stages_ms.ready_to_policy` 统计从结果可用到首次使用的时间，`exposure_to_done` 统计从较早曝光到首次使用所在拍完成的时间，`exposure_to_timely_done` 排除超时结果。程序核对每次交付、时钟、首次引用、过期和重复证据。旧记录缺少调用标记，`policy_usage.status` 为 `unavailable_legacy`，使用次数为空。

另查原记录中的覆盖、跳拍、超时、替换和停止计数。顶层 ready_wait_ge150、policy_ge150、age_ge150 分别是等待交付、整拍处理和总年龄达到 150 ms 的次数，可能发生于同一拍，不能相加。各段 P95 也不能直接相加。总年龄包含采集和正常调度，本工具无法由此推断指令真的多排队了一拍。需要同一时钟的真实发包、反馈和独立地速才能诊断执行延迟。参见[分段延迟对抗](../strategy_v2/mini_race.md)。

用 [shadow_eval.py](shadow_eval.py) 对 [LiveShadow 的逐拍输出](live_shadow.md) 评分。只读日志，无摄像头、控制器或串口调用。目前项目里能核到的是合成双局记录，未找到与真实对手轨迹配对的前后双摄实拍。以下演示只验证时序和计算方式。

```powershell
python -B -m rival_vision.shadow_eval rival_vision/results/live_probe.json --probe --out tmp/shadow_accuracy.json
python -B -m pytest -q -p no:cacheprovider rival_vision/test_shadow_eval.py rival_vision/test_live_shadow.py
```

`--probe` 仅适用 [live_probe](live_probe.py) 的红方短片。参考坐标由 [synthetic](closed_loop.py) 的固定本车位置、相机中心和场景原始位移计算，速度取该直线路径的解析值。不会把检测结果反算成真值。原 [track_eval.py](track_eval.py) 仍然独立比较单镜头合成检测和滤波参数。

金球日志显式标记 `timed_gold=true` 时，允许目标来自较早曝光的相机。仍逐条检查定位时间等于实际参与定位的相机中最晚的曝光。旧金球日志沿用与整组最晚曝光同步的校验。此处评价跟踪器交付的定位，策略是否实际使用另查 [gold_clock](closed_loop.md#金球双摄时间对照)。

## 合成样本中的误差与断流

两局使用同一段 2.7 秒合成运动，不能算成两个独立场景。[逐点结果](results/shadow_accuracy.json)中，每局 10 个新定位，曝光时位置误差 P95 为 18.72 mm，速度矢量误差 P95 为 140.98 mm/s。故意缺少四对图像后，跟踪有效期结束至重获耗时 609 ms。常规赛在决策时沿用曝光位置的误差中位数为 17.80 mm，按匀速模型补偿到 15.29 mm，10 次中 8 次更准、2 次更差。两种做法 P95 都约为 28.2 mm。该轨迹以直线匀速为主，未检验突然换向、遮挡和对手加减速。未据此替换跟踪器。

## 真实场地测量

1. 记录一段连续运行的 shadow.json。可将同一个唯一编号作为 `LiveShadow(..., run_id="run101")` 和参考测量编号。提前标定赛外独立顶摄，量对手底盘中心，统一场地原点、x 向右、y 向下、单位 mm、偏航角顺时针为正。不要用本车中心、检测框底边或跟踪输出代替对手中心。参考数据只能用于赛后评估。
2. 按 [reference.template.csv](../hardware_v3/heading_io/reference.template.csv) 的列序保存对手参考轨迹。每行 clock 为 CLOCK_BOOTTIME，source 为 pi，role 为 reference_only。run_id 和 boot 与该局报告一致。boot 为 [boot_id()](../hardware_v3/stop/log.py) 的本次 Pi 开机标识摘要。sample_ns 是对应原始曝光，uncertainty_ns 填真实计时误差上界，均为整型纳秒。独立时钟须先用同步信号完成偏移、漂移和残差核验，映射到车载 Pi 同一次开机的时钟，保留原始校时证据。不能仅改列名或用接收时间填充。
3. 每次评估一个真实回合。缺少开机标识、混场、样本时刻乱序或时间不确定度超过 5 ms 会被拒收。使用新输出文件。

```powershell
python -B -m rival_vision.shadow_eval run/shadow.json --reference run/opponent.csv --out run/accuracy.json
```

## 各项统计的分母

- `at_decision` 取决策线程收到新定位的时刻，在相同的独立参考位置上比较两种估计。hold 沿用曝光时的位置，constant_velocity 则按[项目已有跟踪器](../hardware_v3/rival/tracker.py)的匀速状态转移，将该次估计的位置和速度推进到交付时刻。两者使用同一批有参考的位置。未匹配时刻单列，既不填零也不推算缺失的参考。此计算只用于离线评估，未把结果回送策略。

- `fixes` 是新定位实际进入决策线程的次数。对齐使用贡献定位的相机中最晚的一次原始曝光，同时复查 `fix.time_s`。另一侧拍得更晚、画面未命中时，不能借它的时间。默认金球链路只接受与整组最新曝光同步的定位，显式启用 `timed_gold` 后可保留单独命中的较早曝光。
- `position_mm` 是二维位置误差的模，`velocity_mm_s` 是速度矢量差的模，能发现方向相反。实测参考在相邻点间线性插值，不跨越大于 100 ms 的间隔，不外推。参考速度为曝光前后各 50 ms 的中心差分，急转时代表窗口平均速度。边界、缺段和未匹配样本分别计入 unmatched，统计只用匹配成功的点。每项报告样本数、P50、P95、最大值和均方根误差。within75、within150 是匹配点中距离误差不超过阈值的次数，不能作能见条件下的召回率。
- `first_fix_ms` 从开始到决策线程首次取得定位。之后按原始曝光加 450 ms 计算定位有效期。若下一次定位交付晚于或刚好到期，记录中断及等到重获的时长。片尾仍未恢复的中断列入 losses，不计入重获分位数。全程无定位时首定位为空，有效时间占比为零。此口径用于两阶段统一诊断，金球未强制因对手丢失而停车。实际停机按 stops 另列。未完成整局时只计到实录结束。
