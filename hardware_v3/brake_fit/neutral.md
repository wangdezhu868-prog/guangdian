# 主机插零和直接换向的实车记录复核

这个入口只读已存档的单车、空载、固定板、单轴换向记录。先比较同一轮组同一方向的两种写包顺序，之后可分别复核原轮、硅胶轮和四个方向。它不控制车辆，不拟合控制器，也不改变[原轮对硅胶轮的入口](grip.md)或[原有辨识](identify.md)。

## 先准备一对记录

在项目根目录用已有 NumPy、OpenCV 环境运行。首条命令生成同轮同面的一对空表，第二条只示意参数位置。把三个变量替换为试验前按仪器与工况确定的正数上限，单位依次为伏、克和毫米每秒。已有表或输出文件不会被覆盖。

~~~powershell
python -B -m hardware_v3.brake_fit.neutral init pairs.csv --face L --wheel stock
python -B -m hardware_v3.brake_fit.neutral audit pairs.csv --max-voltage-v $dv --max-mass-g $dm --max-speed-mm-s $ds --out report.json
~~~

用 init 的 --repeats 选项生成多对空表时，相邻组交替先后顺序。单对可检查流程，无法排除轮温、路面和电池波动。保留原始失败记录。不同面或轮组可以分表，也可以按相同表头合并，确保 pair 与 run_id 不冲突。

表头沿用 [grip.py](grip.py) 的 FIELDS。每个 pair 只包含两条独立试次，区别在 profile。face 表示切换后朝向台架 +X 的车面，F、B、L、R 对应车头、车尾、左侧、右侧。车体坐标正向为前和左。控制版本 controller 记录同一底盘固件、上位机版本和共同设置，处理方式由 profile 区分。

| profile | 按测面投影后的实际写包顺序 | 主机零帧要求 |
|---|---|---|
| reverse | 负速度 → 正速度 → 零 | 直接换向 |
| neutral | 负速度 → 零 → 正速度 → 零 | 换向时至少一帧零 |

首段之前允许静止。相邻相同命令视为同一段。只给末段第一次全零写包标 brake。中间零与第一帧反向命令保留同一原始 decision_ns 和 frame_seq，不能借下一次独立决策补写来源。没有图像输入的台架试次可统一留空 frame_seq。跨决策的归零、保护停机、指令过期或无法确认来源的记录应单独复查。日志只证实写包形状，无法自行排除上游抑制。保留完整原始回调，不裁掉中间零来适配旧入口。

- wheel 取 stock 或 silicone。两条记录使用同一套装配、相同质量条件、相同速度档、相同地面和镜头。两条 run_id 必须不同。固定板经确认填 fixed_checked 为 yes。pieces 为 0，layout、piece_set 和 contact_checked 均为 empty。advanced200 与 load_trace 留空。
- 沿用 [grip 的标定和输入规则](grip.md)。相对表格填 body、log、settings 和 lens 路径。settings 的 mode 用 open_brake，保留真实 setup_id。两条记录的车体几何、坐标变换、同步与分析配置、标定尺度和误差限必须相同。encoder_scale 与 encoder_error_mm_s 来自独立标定。先确认当前固件反馈速度来源，若为命令回显就不能当作编码器测量。
- body 使用 [Recorder](../stop/log.py) 的台架有效片段、成功写完的原始运动帧与原始反馈帧。两端共用 CLOCK_BOOTTIME 时必须同一次启动。跨主机使用已有光学同步。只跟踪 ID4，场内无 ID6。若保留了同帧原片，witness 必须指向相应 raw.y8 并通过[重解码校验](../stop/witness.py)。旧空载角点模式留空，报告单列证据等级。
- 使用 [dispatch](../stop/dispatch.py) 检查决策和写入顺序。保留稳定来向段和完整心跳，反向首帧至终止零帧须至少 300 ms。俯拍应覆盖片段前后，建议在 300 ms 之后保留足够帧间隔和对时余量。禁止混入其他轴、急停手推或带棋试次。

## 读结果时先看时间基准

1. 在 comparisons 查看 excluded。来向地速须在位置和时钟误差下可分辨，与原速度档相容，且编码器没有明显异常。电压、质量、来向速度差超界会保留原始结果并停止该对做差。装配或来源不符则拒绝配对。成功换向不是入选条件，未观察到正位移的结果仍然保留。
2. neutral_minus_reverse 是插零减直换。主比较看 interpolated_from_decision 的 signed_mm_150 与 signed_mm_300。它们在同一相对决策时刻计算台架 +X 的净位移，正差代表插零走得更靠目标面。cross_axis_mm_300 为有符号侧偏。另给 interpolated_from_event，从每条记录第一次改变命令的主机写完时刻开始。插零时这个时刻比第一帧反向更早。不同基准的差值不能相加。所有定时位移均为同步后相邻俯拍点的线性插值，未设帧间动力学界，不能据微小正差宣称真实改善。若取值需借用终止零帧之后的曝光，该项留空并跳过做差。
3. 每次试验的 metrics.host 保留决策、每个中间零、首帧反向和末段制动的纳秒时间。write_gap_ms 仅表示首个中间零到反向的主机写完间隔，直换为零。decision_to_reverse_ms 包含上位机处理和等待，未测量串口收包或电机起效。metrics.feedback 记录从首个改变写包到末段制动前，主机第一次收到超过标定误差的正向速度，以及在它之前有没有收到该轴恰好为零的速度。若反馈先于反向写完返回，会单独标记，不能用它归因于该反向命令。
4. advance_after_reverse_write 只在反向写完后、制动写完前搜索两帧曝光。计及各自对时半宽后，前一帧仍须早于后一帧。沿 +X 前进的量超过两帧位置误差之和，才报告这一对观测及保守净前进量 minimum_mm。interval_ms 相对首帧反向写完，表示发现正向位移的观测区间，无法给出实际速度过零时刻。未分辨出正位移时为 null，可能来自未换向、帧率、噪声或观察时间限制。

## 下位机证据和仿真边界

[D 版反馈](../electronics/chassis_link.py)没有运动帧确认与下位机采样时戳。即使收到过零速反馈，也无法确认哪个串口帧被采样。没有收到零速反馈也无法否定曾经采零。mcu_received_ns 与 mcu_sampled_zero 始终留空。不要把主机写完间隔当成实际中性保持时间，或用模拟排队时刻冒充实测。

实测位移已经包含当次串口、下位机、轮地和机械响应。此处不会再运行 [GMR](../electronics/gmr.md) 或添加延迟。与 [phase_wire](../../rival_vision/phase_wire.py) 或 [phase_dwell](../../rival_vision/phase_dwell.py) 对照时，分别对齐决策或首个变更写包，并从同一基准比较整条响应。已有从实际写包开始辨识的等效模型不能再串接一套相同的平滑和串口等待。四段记录不进入旧三段模型。

## 合成回归

~~~powershell
python -B -m pytest -q hardware_v3/brake_fit/test_neutral.py
~~~

默认审核只接受 Pi 来源。仅验证合成格式时给 audit 添加 --synthetic，结果标为 synthetic_only。测试覆盖四面符号、同一轨迹不同写包时刻、缺少中间零、反馈未见零、反馈恰好为零、错误来源或时钟、过期包、错段、重复和失配试次以及切换后没有地面前进的情形。合成结果不提供实车性能、运动授权或涵道依据。
