# 固定板原轮与硅胶轮的配对复核

空载重复试次可进一步做[四向驱动与制动辨识](identify.md)，按整轮隔离训练和验证。另用[主机首次发包](../stop/dispatch.md)区分执行等待和正常重发。

**只读取已存档的台架记录。** 目标是用同一场地、同一棋阵、同一控制版本区分轮速跟不上、编码器读数比车身快、边缘漏棋和换向延迟。没有实车或真实棋面数据时，仅能做合成回归。程序没有发车、刷机或硬件通信能力，无论结果怎样都不授权开动或启用涵道。

## 最小例子

从项目根运行，使用已有 NumPy、OpenCV、pytest 环境。

```powershell
python -B -m pytest -q -p no:cacheprovider hardware_v3/brake_fit/test_grip.py
python -B -m hardware_v3.brake_fit.grip init pairs.csv
```

首条命令在临时目录生成合成顶标、真实格式的发包与反馈字节，覆盖四向正推停车和四向反向切换。第二条生成 UTF-8 表头与 40 个待填记录。已有两组对应日志时，可仅保留同一 pair 的原轮与硅胶轮两行验证入口。所有输入、试次摘要和原始失败记录都另存。

每轮包含以下 20 对，默认一轮用于查缺。需要五次重复时使用 `init pairs.csv --repeats 5` 创建新表，程序按相邻组和轮次交换先后顺序。一次重复不能证明改装更优。

可直接复制[单轮空表](grip_template.csv)到对应试验根目录使用。命令和表格只用于记录，不能控制车。上电前必须先验证实际控制板、停止与断流保护。

| 档案 | 每个测面 F、B、L、R | 观察对象 |
|---|---|---|
| stop | 原轮、硅胶轮各 0、1、5、15 枚 | 平台速度、轮地差、停车前缘、侧偏、掉棋 |
| reverse | 两轮各一组，空载 | 原先沿反方向，改为朝测面运动，观察 150、300 ms 真实位移 |

通过 [独立停机检查](../electronics/README.md) 前，保留断电静检和合成复核。原有 [停车试验](../stop/README.md) 和 [测力夹具](../force/README.md) 的使用范围不变。不能用带棋数据代替空场停车验证，也不可用动力车推测力传感器。四个底盘承力孔仍待实测。

## 表格怎么填

- `body/log/lens/settings` 分别是 [Recorder](../stop/log.py) 的 JSONL、[俯拍角点](../stop/overhead.py)、俯拍相机内参、当次标定配置。路径相对表格。保留 segment、每次写出后的 tx、实际反馈 feedback，归零首帧标 brake。时钟与光学对时沿用 stop，使用 ID4 代表车顶，场内没有 ID6。多台设备的 boot 标识必须来自各自记录。工具复用原有顶标与地标。
- `pair` 一对独立试验共用的编号。`wheel` 填 stock 或 silicone。`run_id` 是每条记录自己的唯一编号，必须与两端日志和 settings 一致。每套装配的 `setup_id` 在 settings 内记录。空载用原有 open_brake，带棋样本在本工具专属 settings 内标记 `mode=fixed_push`，沿用单车定位参数。请保留原始文件。不要给空场记录补写带棋标签。
- `session/surface/controller/plate/layout/piece_set` 填本批次、路面、控制版本、固定板、初始排列、同批棋子的编号。空载后两项填 empty。两边必须一致。布局中记录边缘各棋位置和相对推板偏移，避免对齐误差冒充轮材收益。按 [原板测面定义](README.md) 使待测面朝台架 +X。reverse 的测面指换向后的方向，之前的地面位移须确实相反。
- `mass_g` 为实秤整车克数。`encoder_scale` 按每次换轮后独立低滑移标定的地面速度除以 D/GMR 反馈速度填写，不能用本次推棋记录自校正。`encoder_error_mm_s` 填修正后的总绝对误差半宽，含轮径、姿态投影、波动和同步。正值。确认 D 版固件实际返回编码器估速，若仅回显命令则此方法不适用。
- `fixed_checked=yes` 确认固定板。`contact_checked` 空载填 empty。带棋的录影核对完成后填 yes，包括未推成、棋散开或部分丢失。`advanced200` 填同一录像中沿台架 +X 从起点到停稳至少推进 200 mm 的枚数，空载留空。若有未可靠辨认的棋，请保留失败录像与原因，不虚填 0。此列由人工复核，同样的 200 mm 用于[推棋对齐仿真](../upgrade_review.py)，与裁判计分分开。
- `witness` 填每次带棋试验的独立录像路径。选择了原片留存的试次无论带棋还是空载都要填对应的 raw.y8。旧角点模式的空载试次可留空，旧独立视频仍可用于带棋人工复核。普通视频只在本地流式计算摘要，要求能看清棋子、试次编号和距离基准。相同视频、同一启动期间相互重叠的车载记录、合成试次前缀都不能冒充不同的 Pi 观测。
- 同一对须使用相同的输入速度档、棋阵与相机内参。stop 要求单档到持续零速。reverse 要求反向档、目标档、零速，目标档连续覆盖 300 ms。保留稳定入段和充分的俯拍前后覆盖。若指令还包含转向或斜移，另行分析，不能当作单向配对。

## 从同帧原片生成接触记录

若有 [俯拍原片](../stop/README.md)，无需另外拿手机拍摄或自行拼接时间。先将试次的整套文件放在同一根目录。下面以 trial 子目录举例。用真实档案文件名替换示例。settings.json 应对应本次 fixed_push 和实际同步配置。

```powershell
python -B -m hardware_v3.stop.witness trial/frames --lens trial/lens.json --settings trial/settings.json --pieces 5 --label-template trial/labels.csv --trace trial/blank.json --top trial/replay_top.json --preview trial/inspect --frames 90 179
```

空白标注文件自动带原片摘要、元数据摘要、启动标识、同步参数、真实逐帧曝光和灯区值，所有 count 初始为 null。检查需要的全部原帧，可分段导出到新目录。每段复制本次 labels.csv 第一条数据行，保留自动写入的试次编号、元数据摘要和棋数，只填最后三格。首尾帧均计入范围，不得交叠。以下演示三段，第二列缩写仅为排版方便，实际须保留模板的 64 位摘要。不要把旧三列表直接套给另一试次，须回看原片，确认无误后填入本次模板。

```csv
run_id,meta_sha256,pieces,first_frame,last_frame,count
F-stop-5-1-stock,保留本试次摘要,5,90,123,5
F-stop-5-1-stock,保留本试次摘要,5,126,152,4
F-stop-5-1-stock,保留本试次摘要,5,153,179,0
```

```powershell
python -B -m hardware_v3.stop.witness trial/frames --lens trial/lens.json --settings trial/settings.json --pieces 5 --labels trial/labels.csv --trace trial/reviewed.json
```

帧 124、125 和所有未列出的帧保留未知。试验表的 log 填 trial/replay_top.json，witness 填 trial/frames/raw.y8，load_trace 填 trial/reviewed.json。载荷未核实的旧记录仍留空。复算时须保留和 raw.y8 同目录的 metadata.json。程序从原片重新识别地标和车顶标，与 log 逐项比对。区间 CSV 写入 reviewed.json 后会在复算时重新核对试次、元数据摘要和件数，再次展开原区间并比对逐帧值。原先直接写 count 的手工逐帧记录仍能读，须人工保证来源。错帧、改曝光、错用试次或改动灯区记录均拒收。接触数与推进数仍由人工复核，没有自动证明接触力或识别棋种。

## 同起始棋数怎样核实实际带载

表尾 `load_trace` 填相对于 CSV 的投影视角录像标注 JSON 路径。空载留空。带棋记录如果无同步影像，或沿用缺这列的旧表，仍保留人工推进数和单次轨迹，但停用该对的轮地差及停距比较。请勿把未同步的手机录像按名义帧率或文件时间强行对齐。录像摘要可用 `Get-FileHash -Algorithm SHA256 -LiteralPath 试次.mp4` 读取，填小写十六进制。

以下两帧为格式片段，不能覆盖完整测窗。标注者须逐帧核对录像和曝光元数据。用同一段观察标记一组连续画面时，需把标签展开到每一真实曝光上。

```json
{
  "schema": 1,
  "source": "pi",
  "run_id": "F-stop-5-1-stock",
  "pieces": 5,
  "video_sha256": "本次见证录像的摘要",
  "clock": "CLOCK_BOOTTIME",
  "boot": "录像设备本次启动标识的摘要",
  "sync": {"mode": "shared_host"},
  "readout_ns": 0,
  "events": [
    {"frame": 0, "sensor_ns": 832100000000, "exposure_us": 1000, "count": 5},
    {"frame": 1, "sensor_ns": 832120000000, "exposure_us": 1000, "count": 4}
  ]
}
```

- `frame` 从零连续编号，`sensor_ns` 为该设备实际曝光开始时刻，`exposure_us` 来自采集元数据，`readout_ns` 为行读出时差上界，全局快门可填 0。录像、试次编号、开机标识及同步时基必须配套。只有逐帧对应同一真实影像，才能复用角点日志的曝光时间。工具无法从视频摘要验证人工标记真伪。
- 与底盘发包记录在同一主机、同次启动时选 shared_host。独立录像机需按 [原双机光学对时](../stop/README.md) 留下同一组非周期明暗变化，`sync` 使用原设置中 optical 格式的阈值和时钟误差参数，按该台录像设备复核。每帧额外填写光区亮度 `level`，范围 0–255。程序用 [ClockMap](../stop/sync.py) 独立对齐录像和车载光区，不以接收时刻替代曝光。
- `count` 为从固定推板直接或通过前排传力、仍形成连续受推棋群的可见棋子数。空推填 0，遮挡或接触状态无法分辨填 null，不能直接用初始棋数批量补齐。仅按视频可见接触作近似，无法证明推力或瞬间法向载荷。停下后不再要求测静态接触力。
- 分两段复核。测速窗从制动指令前 pre_duration_s 开始，制动窗到已确认静止尾段的起点为止。起止端加上参考轨迹同步误差，指令时刻取原始发包纳秒。两段均需曝光时刻上下界完整夹住窗口。相邻帧按同一时钟速率上界核间隔，沿用 max_frame_gap_ms。缺帧超限、未知标记或少棋时不宣称持续满载。逐帧验证仍不能排除帧间短暂脱离。
- 比较时两车都要在测速窗持续达到该组的初始棋数，才计算速度及滑移差。进入制动后才掉棋可保留之前的速度差，暂停停距和全程姿态差比较。即使两车测窗内都只剩 11 枚，也不能据此声称验证过 15 枚。完整数据看 `comparisons[].outcomes`，含推进数、`load_review` 两窗的最少接触数、首个缺载帧及曝光时间区间。缺载可能包含从未接触的棋，无法与先接触后掉棋自动区分。保留这些失败试次，不把它们删除以后再比较推进效果。

## 读取结果

下例数值仅演示如何传参，依次限制一对试验的平台电压差 V、整车质量差 g 和入段地速差 mm/s。按独立的实测精度和试验设计预先确定这三个界限。

```powershell
python -B -m hardware_v3.brake_fit.grip audit pairs.csv --max-voltage-v 0.2 --max-mass-g 10 --max-speed-mm-s 10 --out paired_measured.json
```

输出只新建。重复日志、缺反馈、不同输入、不同条件、混入合成样本会拒绝成批汇总。越过质量或电压差界限、入段直线拟合失败则在 comparisons 列出 excluded，保留原始指标。入段地速不匹配仍可看符合载荷条件的速度差和带棋数差，暂停比较停距和反向位移。考虑到推进数也受行驶时间影响，只有两侧起至零速的发包窗口时长差小于 1 ms 才列出 advanced200 差值，原始人工读数保留在 runs 和 outcomes。missing_cells 列出缺乏可比较的停距或换向记录的组合。即使为空也不代表重复次数足够。

| 字段 | 判读 |
|---|---|
| witness_level | same_exposure_y8 为复算过的原片，independent_video_manual 为另拍录像的人工证据，legacy_corners_only 为旧空载角点，synthetic_only 为合成数据。原片身份一旦出现在日志或标注里，空载也不能改填普通视频 |
| approach_status | moving 需要整个测速可行区间下界高于零，使用与既有滞后拟合相同的数值容差。zero_not_excluded 表示未能排除静止，unstable 表示平台拟合不成立。保留疑似堵转或空转的反馈、轨迹和掉棋结果，停距与换向指标留空，不计有效覆盖。任一侧不能确认入段运动，就不统计该对的停距和换向差。带 stationary 标记的手推记录禁止当作驱动测量 |
| approach_ground_mm_s / approach_encoder_mm_s | 入段沿运动方向的俯拍拟合速度与修正反馈中位数。两者都低于请求，先看电机与供电；不能仅凭两数确认限流 |
| slip_proxy | (修正反馈 − 俯拍速度) / 修正反馈。反馈下界不大于零时留空。是车体合成速度残差，不能直接换算任一滚子的静摩擦系数 |
| encoder_above_ground_band | 修正反馈最小值减误差仍超过俯拍可行速度上界。先排除轮径、IMU 偏角及编码器比例错误 |
| stop_final_mm / stop_peak_mm / edge_peak_mm | 以首次零速发出时的车心或板前缘为原点。分别看最终车心、采样最远车心、采样最远板缘。帧间极值不保证捕获 |
| signed_mm_150 / signed_mm_300 | 换向后的有符号车心位移。负值意味着仍在原点后侧。分开看 prior_mm_s 和 cross_mm_300 |
| silicone_minus_stock | 在同批、同面、同条件按对相减，报告有效对数、中位数、最小最大。停距、滑移和侧偏希望降低，整带推进数和换向位移希望提高 |
| runs 中的 arena_gap | 空载同向制动或反向时，以实测入段地速为初值，用已发送的速度指令和 ArenaV2 的 5 ms 固定参数重算。observed_minus_sim_mm 为观测减预测。正停距残差表示比模拟走得远，换向残差须连符号解读。带棋、速度不稳定或超出模型范围时不作空载比较 |

**后续决策**　先排除合成与伪重复样本。实测录像中若边缘棋丢而速度正常，先复核横向偏差。若原轮反复出现明确轮地速度差，且硅胶轮降低残差、保持或增加有效推量、停车及换向未恶化，才有换轮依据。两组都有实测持续打滑且独立核实轮载、轮径、驱动能力与测量误差后，再讨论下压力。软件仅报告疑点，不会自动判定需要风扇。
