# 前后双摄到决策与底盘帧的无动力回放

要核对一次绕行用了多旧的对手位置，加 `--trace-route` 后执行[定位龄期与当前路线复核](route_evidence.md)。该选项已包含 `--trace-policy`，两项默认均关闭。

追加 `--trace-policy` 可记录实际策略网络调用、路线沿用与仲裁后的动作。详见[网络前向证据](policy_trace.md)及[同画面对手信息干预](paired_fix.md)。

[从新定位到动作的复核](reaction.md)逐条追踪是否使用、来自同一决策的速度何时能通过检查，以及与上次成功速度是否相同。通过门控的次数不能作为对手引起换速的证据。

**已验证的时序例子**　[旧链路](results/gold_clock/legacy.json)与[启用曝光时间的链路](results/gold_clock/enabled.json)输入会话摘要完全相同。前摄早 20 ms，交替识棋，假设处理 75 ms。旧金球丢弃了全部 10 次来自前摄的定位，新链路消费了 10 个不同的有效时间戳。常规两支各 10 次。均没有发送底盘帧。固定时长是人为设定，不能代表 Pi 算力。

另用 [live_probe 的同曝光合成记录](results/gold_clock/probe.json)跑实时线程，开启交替识棋、50 ms 决策相位和金球曝光适配。旧记录中常规和金球各投递 13 组新图，分别有 10 次定位，缺少策略实际使用次数，没有跳拍。两者从曝光到投递拍结束的 P95 分别为 176.2、163.2 ms，视觉结果就绪到决策开始的 P95 均为 63 ms。Windows 本次单调时钟有约 15 至 16 ms 的台阶，日志中的零毫秒表示未跨越计时刻度。参见[逐拍核对](results/gold_clock/evaluation.json)及[实车无真值的分段检查](shadow_eval.md)。两次实验不使用车载实拍。

## 在线投递、实际使用和心跳检查

新版[实时合成记录](results/consumption/probe.json)在本机用高精度单调时钟重放。常规和金球都投递 13 组图，实际首次用于策略的分别是 11、13 组，策略调用次数含记忆拍分别为 12、15 次。两者均使用 10 次对手定位，未发生超拍。[原始曝光与轨迹复核](results/consumption/eval.json)

在另一段[合成错峰回放](results/consumption/playback.json)中，用本机实测图像处理耗时，前摄提前 20 ms，决策相位 50 ms。heartbeat 只按 25 Hz 检查，heartbeat_ready 在原时刻以外还在每次结果就绪时检查，重合时仅算一次。两者均复核航向、决策年龄、最新反馈和失能锁存。在 2.7 秒内分别有 68、86 次检查。常规通过的独立决策都是 11 次，金球均为 14 次。常规首次通过检查的指令年龄 P95 从 40 ms 降至 3.41 ms，金球从 40 ms 降至 0.57 ms。P95 为向上取整的经验分位数，样本很少，仅用于代码路径验证。

trace 逐格记录主机检查时刻、原决策起点、是否周期心跳、门控状态、限幅后的前向和左向 mm/s 及逆时针 mrad/s。被抑制时向量为全零。这里只比较假设检查时机，未测 USB、MCU 或电机响应，两个路径发送帧数都是零。真实写出时序看[被动发包记录](../hardware_v3/stop/dispatch.md)。

```powershell
python -B -m rival_vision.live_probe tmp/usage_probe.json --alternate-chess --phase-ms 50 --timed-gold
python -B -m rival_vision.shadow_eval tmp/usage_probe.json --probe --out tmp/usage_eval.json
python -B -m rival_vision.closed_loop --demo --demo-front-lead-ms 20 --alternate-chess --phase-ms 50 --timed-gold --measured --out tmp/usage_playback.json
```

以 [closed_loop.py](closed_loop.py) 为入口，接入 [Pi 原始采集](../hardware_v3/field/README.md)、棋子 YOLO11n、[对手定位与融合](pipeline.py)、[卡尔曼跟踪](../hardware_v3/rival/tracker.py)、[常规 whole294 观察模式](../strategy_v2/whole294_stream.md)、金球原 PPO 和 [Mini 车端换算](../hardware_v3/electronics/chassis_link.py)。仿真中的对手位置、棋子真值、未来位姿不进入决策。只读取本地录像，永不打开摄像头、串口或发车。运行结果用于核对接线、时序和算法，不能替代实车闭环试跑。

## 直接复现

在项目根目录用带 NumPy、OpenCV、ONNX Runtime 和测试依赖的本地环境运行。每次选择空闲输出路径。默认校验并临时读取 `strategy_v2/results/whole294/mini294_full_lab.zip` 的 models 子树和同目录 bundle.json。也可指定已解压的 `--models 目录`。还需 `vision_net/xiangqi11n.onnx` 及 `rival_vision/results/paired_cut`。模型、实拍素材和原始日志留在本地。

```powershell
python -B -m rival_vision.closed_loop --demo --measured --out tmp/vision_measured.json
python -B -m rival_vision.closed_loop --demo --measured --alternate-chess --out tmp/vision_alt.json
python -B -m rival_vision.closed_loop --demo --measured --alternate-chess --phase-ms 30 --out tmp/vision_shift.json
python -B -m rival_vision.closed_loop --demo --latency-ms 75 --out tmp/vision_fixed.json
python -B -m pytest -q -p no:cacheprovider rival_vision/test_closed_loop.py
```

演示使用同一批合成 320×192 场景，分别从全新状态回放常规和金球，特意丢失四组图像及一拍底盘反馈。单局 2.7 秒，不能观察 102、105、111 秒的末段建议。合成图里的棋形只用于探查通路。另有测试复用 [14 枚带字棋的透视渲染](near_eval.py) 与实装推理，比较同时和轮换识棋输出、未观察侧的棋盘记忆。测试需要 Windows 仿宋字体。

### 两种实测前可比较的方案

默认同时识别两路棋与对手。加 `--alternate-chess` 后，每处理一组图像仅对一路执行棋子检测，前后轮换，两路仍检测对手。未执行棋子检测的一侧不提供空场证据。换局恢复为先看前摄。这个方案降低单拍计算量，同时将每侧的棋子采样频率约减半。被丢掉的输入、遮挡和对方快速移棋都可能增加误差。在相同实拍录像上比较停机、目标失联、棋子误识和门线漏判，确认收益后再选型。

**错峰对照**　`--phase-ms` 可在 [0, 150) ms 范围调整首个决策的时刻，后续保持 150 ms 间隔。默认 0。举例，第一组在 60 ms 复制完成，若处理需 100 ms，150 ms 时还读不到，通常要等到 300 ms。首拍推迟 30 ms 后可在 180 ms 使用。若相机周期漂移、增加决策启动时间或反馈过期，延迟可能反增。每条样本的原始时间、策略净时钟和结束判定均不移动。录像末尾强制追加或替换为停止预览，含不足完整赛时的片段。

## 金球双摄时间对照

默认沿用旧链路。加 `--timed-gold` 后，金球 PPO 接收[视觉适配器](gold_clock.py)保留的目标实际曝光时刻、滤波坐标和卡尔曼速度。常规赛不变。可把同一张前摄合成图的曝光设为比后摄早 20 ms，固定收图和处理时刻，隔离两路时差的影响。

```powershell
python -B -m rival_vision.closed_loop --demo --demo-front-lead-ms 20 --latency-ms 75 --alternate-chess --out tmp/gold_clock_legacy.json
python -B -m rival_vision.closed_loop --demo --demo-front-lead-ms 20 --latency-ms 75 --alternate-chess --timed-gold --out tmp/gold_clock_enabled.json
python -B -m pytest -q -p no:cacheprovider rival_vision/test_gold_clock.py rival_vision/test_live_shadow.py rival_vision/test_shadow_eval.py
```

比较金球报告的 `rejected.gold_unsynced`、`fixes` 和逐拍 `gold_clock`。想单独考察推理延迟，可将两条命令的 75 同时换成 120，另选输出路径。`--demo-front-lead-ms` 仅允许合成演示，范围 0 至 35 ms。对真实录像可加 `--timed-gold`，两路曝光时间直接读自录像。

每对图仍以较晚曝光作为棋盘包时间。跟踪器须用两次不同曝光确认对手，单路命中保留该路时间，多路融合保留参与定位的最晚曝光。若较早图像在决策时已满 300 ms，则整组丢弃并计入 `dropped.expired_mail`。同一定位最多作为一次新证据，后续拍次继续增加观测年龄。速度使用原跟踪器的估计，沿用策略的限幅和滤波。没有用决策时间差重新估速，也没有把位置外推到决策时刻。重新确认新轨迹时不混入前一段速度。

`fixes` 统计交给决策线程的定位。策略可能因其他通道超时没执行，实际使用应看 `rows[].gold_clock.used_s`，单位为开局后秒数。空值表示本拍没有新定位参与决策。`last_age_ms` 记录最近使用过的定位距决策时刻的毫秒数，尚无历史定位时为空。整项 `gold_clock` 为空表示本拍未进入金球策略。PPO 对手有效位仍为 1.8 秒以内的轨迹记忆，不能当作本拍视野内命中。

## 使用真实录像

1. 按 [field 标定说明](../hardware_v3/field/README.md) 完成两路内参及棋顶 17 mm 平面测量。需要 lenses 和 plane 两个目录，每个均含 front.json、rear.json。记录相机光心 centers.json，两个键 front、rear 各为三元数组，单位毫米，依次为车身前、右、高。程序核对相机、光学配置、去畸变参数、分辨率、平面高度、来源及内参验收结果。
2. 使用原始 field.record 生成的目录，其中有 session.json 与原始 PNG。保留前后两路，摄像头必须在同一台 Pi 上。采样间隔须足以做跟踪，默认稀疏留图只适合标定。若要连续留图，先核对存储吞吐、容量和采集日志中的丢帧。只使用保存成功且曝光相差不超过 35 ms 的帧对。
3. 另备同一时钟的本车定位与下位机反馈日志 motion.json。常规和金球分开，单个文件覆盖一段不暂停的连续记录。暂停、重新发车或金球换局要单独回放。时间戳为本次开机 CLOCK_BOOTTIME 的整型纳秒。使用车载定位输出，赛外顶摄只用于独立评分。输入不接受对手坐标、识别框、真值标签或回填未来观测。

```powershell
python -B -m rival_vision.closed_loop --recording run --motion motion.json --lenses lenses --planes plane --centers centers.json --measured --out run_report.json
```

motion.json 的格式示例如下。示例数值只说明格式。session_sha256 为原始 session.json 文件摘要。sample_ns 是原始采样时刻，ready_ns 是车载系统实际可用时刻。位姿采用场地坐标 x 向右、y 向下，单位毫米，航向顺时针为正，单位度。heading_cw_deg 为本局目标航向。反馈列表可以为空，此时所有预览帧都被禁止运动。有反馈时，每行除时间外提供 feedback_hex，即 WHEELTEC D 默认 GMR 的完整 24 字节反馈帧十六进制字符串。系统按采样与可用时刻分别把关。

```json
{
  "source": "pi",
  "session_sha256": "填写实际文件的 SHA-256",
  "clock": "CLOCK_BOOTTIME",
  "team": "red", "golden": false, "heading_cw_deg": 0,
  "start_ns": 10000000000, "end_ns": 12300000000,
  "poses": [
    {"sample_ns": 10000000000, "ready_ns": 10004000000, "pose": [450,1000,0]},
    {"sample_ns": 10050000000, "ready_ns": 10054000000, "pose": [455,1000,0.1]}
  ],
  "feedback": []
}
```

### 从现有车载定位程序导出 motion.json

[MotionLog](motion_log.py) 只依赖标准库和已有车端协议解码。将下列调用接到已有定位、反馈日志上，直接记录采样与实际可用时刻。程序本身不会定位、读取硬件或控制底盘。采集相机应先启动并稳定，定位日志从本局开始时刻写到停止时刻，最后等相机采集完成再做绑定。启用前要核对控制板协议。无法取得原始反馈与时间时省略 feedback 回调，禁止以回放时刻补造车载反馈。

```python
from rival_vision.motion_log import MotionLog

log = MotionLog(round_start_ns, "red", False, heading_cw_deg)
# 每次有新车载解算结果时
log.pose(sample_ns, ready_ns, x_mm, y_mm, yaw_cw_deg)
# 每次有来自底盘的完整上行帧时
log.feedback(feedback_sample_ns, feedback_ready_ns, raw_frame_bytes)
# 两路记录结束后，绑定 field.record 采集目录
log.export("run", round_end_ns, "motion.json")
```

导出绑定的是 session.json 字节摘要。必须另行核对日志与图像确实来自同一次开机、相同设备和同一轮，摘要不能证明样本来源。视角、时钟、采集顺序、帧校验或时间范围错误会终止导出。已存在的结果文件不会覆盖。

## 输出判读

- 每份结果的 heartbeat 是独立的 25 Hz 离线检查。按当时已就绪的反馈、位姿和决策复用底盘检查，始终保留原决策时刻。反馈达到 120 ms、位姿达到 100 ms、决策达到 220 ms 均不得沿用。失效时取消当前命令，收到失能反馈则本段锁止。即使 150 ms 决策采样点都能收到反馈，中间仍可能失效。此处不验证真实心跳发包、硬件急停或制动距离。
- [两种识棋方式实测](results/loop_bench.json)与[0、30、50 ms 错峰对照](results/loop_phase.json)使用相同的 14 对合成图和本机单核计时。每组各三轮，原始样本、耗时和有效定位次数保存在 runs，stats 为最小、中位和最大。常规赛轮换识棋在 50 ms 偏移时，新图曝光到指令预览的 P95 中位数约 155 ms，未错峰约 255 ms。金球约 151 和 251 ms。两组对手定位次数中位数都是 10。此时序仅适用于该采样相位，不能据此预设车载值或认为棋种识别没有损失。
- 从项目根运行 `python -B -m rival_vision.loop_bench tmp/loop_bench.json` 和 `python -B -m rival_vision.loop_bench --phase-sweep tmp/loop_phase.json` 可另存对照。使用 `--demo --measured --alternate-chess --phase-ms 50` 单独看候选效果。

- 每 150 ms 尝试一次决策。位姿必须在推理开始前可用并夹住曝光时刻，插值跨度不超过 100 ms。等待处理的旧帧组被更新帧组取代时记为 `superseded`。两次决策间完成多组时，只投递最后一组完整结果，连同对手定位一起覆盖，记为 `replaced_observation`。交付时较早图像已满 300 ms 则记为 `expired_mail`。未进入策略的包在恢复时再次核龄，过期记为 `expired_before_use_camera` 或 `expired_before_use_radar`。已被策略消费的记忆仍按原有时限处理。普通对手跟踪至少需要两次不同曝光，常规模式用 tracker 通道，原代码沿用 radar 这个键名。默认金球链路只用同步的相机观测。异步两摄若目标只在较早的相机中，可能被 gold_unsynced 拒收。
- `--measured` 按每组在本机测到的读图、去畸变、检测、融合和跟踪耗时安排完成时刻，另计实测策略计算时间。从原始录制时钟重建异步时序，未测出真实 Pi 调度、串口和电机响应。`--latency-ms` 使用固定的图像处理时长，策略计算时间仅单列，演示省略参数时默认为 75 ms。
- `jobs` 给出每组开始、完成、投递时刻和识棋视角。`rows[].camera_ns` 和 `fixes` 记录决策线程收到的相机包和定位。`fresh_exposure_to_preview_ms` 从投递的较早曝光算到预览时刻，包含前置检查失败的拍次。策略究竟有没有使用这组输入，应看逐拍 `policy_use` 和汇总 `policy_usage`，字段与[在线记录](live_shadow.md#区分交付与策略使用)相同。`local_over_budget` 在实测模式统计图像处理超过 150 ms 的组数，固定模式与指定预算比较。
- 实测模式下，上一拍返回前不会开始下一拍。策略耗时达到 150 ms 时，本拍只预览停止，记作 `late_policy`。下一次按实际可用时刻轮询，漏掉的整拍记为 `skipped_ticks`。跨越结束时刻的结果丢弃，保留准时结束标记。`pose_ns`、`feedback_ns` 是决策启动时已可用的样本时间，`preview_pose_ns`、`preview_feedback_ns` 是完成时重新检查的样本时间。中途有失能反馈则从该预览起锁止，不能被更新的正常反馈掩盖。
- 常规对手定位超过 450 ms 和相机超过 600 ms 的停机在 policy_stops 中统计。底盘另查反馈与位姿时效、航向和轮速预算，preview_gates 记录结果。假定外部停机许可已具备的预览只计算字节，缺反馈、禁用和过期均不给运动帧。禁止将预览文件作为车载串口指令流。常规末段 windows 只记录建议，实物采集未执行这些干预，不能由此推算胜率。
