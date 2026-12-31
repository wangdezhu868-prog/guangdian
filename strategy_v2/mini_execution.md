# Mini 麦轮四面推棋联调

**当前选择**　保留 294 mm 四面固定板、锁航、等比例分配轮速、常规 whole294 和金球原 PPO。主动拨送仅保留空门、单棋、短距且需要前出拦截的试验。轮材等实测，涵道暂不投入。所有实车指令均停留在离线预览，车底四个孔仍待测。

## 旧定位误绕与双摄选棋 · mini-sight-0.20.0

[横穿第 600 ms 的误绕](../rival_vision/phase_full.md)已完成 424 条归档和 174 条改动作后的双摄闭环复演。正常通过的 29 条触发记录，首次获准绕行就停一拍，平均多靠近原航点 16.7 mm。直接前探多靠近 22.9 mm，但折返接触提前 70 至 120 ms。保留停车保护，下一步检查首次减速的时刻。GPU 70400 条为冻结请求的执行回放。两拍退让反例仍有重叠。

[回防站位与实际可见范围](../hardware_v3/coast/return_blind.md)修正了下文默认来棋已被认出的假设。在同批旧线路上加入整面视野和匿名关联后，短拨 640 mm 为 48/96。另取新线路，两档采样相位下，短拨无侧移、目标从 640 改到 610 mm 均从 72/96 增到 84/96，但多用 110 至 115 ms 确认站稳。610 只列入试验。真实双摄用 [return_log](../hardware_v3/coast/return_log.py) 记录棋心、曝光位姿和交付，暂不接管车。

## 回防动作与横穿恢复 · mini-return-0.19.0

[回防 4800 条 MuJoCo 轨迹](../hardware_v3/coast/return_clock.md)在获准回防后看到第一帧来棋，就让 640 mm 回位航点向同侧偏 147 mm，保持 160 ms 后回中线。假设每 50 ms 曝光、85 ms 后可读、每 40 ms 更新回位请求。新线路每组 96 个条件，原厂目标平滑下固定板两种采样相位均为 58 → 58，短拨分别为 48 → 72 和 52 → 70。全部在 3 秒时回稳。仅用于单面、空门、贴地单棋的短拨试验。多棋、错误关联和真实视野仍待验证。

[横穿与突然折返](../rival_vision/lane.md)按曝光时间复核了 218 条合成轨迹。内缘连续外移仍可能误判。已经短退的 11 条正常横穿记录，试着恢复旧前探航点一拍可向前约 13 mm，但对手在决策时向内偏 7.5° 折返，模型接触由 5 条升至 8 条。保留过期定位停车。用 [lane_shadow](../rival_vision/lane_shadow.py) 只读诊断实拍 PhaseShadow 记录，不能直接给出净空。

[插零实测入口](../hardware_v3/brake_fit/neutral.md)分开比较同一轮组、同一方向的空载直换与主机插零。分别对齐决策、写包、反馈和俯拍位移。下位机是否采零不能由主机日志判定。先测原轮和硅胶轮四向，不改固件，不启用涵道。

## 串口换向与主曝光时刻 · mini-phase-0.18.0

[84 条时序对照与 400 组采样](../rival_vision/phase.md)复现首个 415 mm 开局。标称时序下，原厂直换 195 ms 后开始反向，主机先发零、等下一心跳再反向为 85 ms。辅助识别晚到 2 ms 会错过整拍。按预计收包时刻保持至少 10 ms 零值，400 组设计时序都采到了零，其中 50 组比单纯等下个心跳更晚采到反向值。未接真车，不调整原厂固件。

## 横穿后折返与换向复测 · mini-edge-0.17.0

[可见框、组合停车和短退报告](../rival_vision/edge.md)补上了只看见部分车身时的方向记录。12 个新折返开局中，完整留足间距从 2 个增至 4 个，已确认车后畅通才允许短退时为 5 个。正常横穿平均少前进 48.5 和 60.9 mm。换向清零后同为 415 mm 起距的两例，在时序与抓地扰动下分别有 0 和 908 次进入保护区，各测 1,600 次。保留现有固件和主策略，下一步在闭环重测相机相位与恢复前进的时机。

## 0.16.0 近距识别改善后，何时恢复原航段

**[近距训练与闭环复核](../rival_vision/quality.md)**　12 个新开局各配继续横穿和折返。近距模型让策略收到定位的轨迹从 6/24 增至 12/24，同时因历史位置触发的多余横移从 4 拍升到 8 拍。两种加快初速估计的方案均未减少这些横移。暂只用近距模型配原跟踪器做旁路比较，双摄实拍尚待实测。

**[向内折返反例](../rival_vision/results/quality/inward/summary.json)**　3 个触发开局中，对手 X 坐标固定时，允许有条件地推进一拍，6 条轨迹平均多靠近原路点 36.4 mm。192,000 条 GPU 执行回放提示纵向靠近风险。重新闭环后，保留一拍 97.5 mm 额外余量能挡住 2.5° 样本中的过早放行，5° 向内折返仍出现模拟接触。没有变更原车控。145 项相关测试通过。

## 0.15.0 看不见对手时，先减速还是继续推进

**[204 条合成闭环与 281,600 条执行回放](../rival_vision/cross_probe.md)**　补帧不降低确认门限。已知漏检开局中，150 ms 前摄命中和 200 ms 主对确认使策略在 300 ms 首次获得定位。7 组新场景的 14 条对照里，单纯补帧前后均为 6 条确认。补帧配合失联制动有 2 条重获，其中 1 次轮廓不完整。保留原默认策略，优先核查截边定位和速度误差。

**制动与实车接入**　415 mm 起距、0.30 m/s 预算下，首次无定位制动从 600 ms 提前到 450 ms 可消除本轮固定时序的保护区侵入，GPU 延迟扫描最小余量只剩 1.45 mm。空场会误停，不能直接部署。[可选 FrontShadow 入口](../rival_vision/front_shadow.md)通过 22 条合成原始画面回放，实际双摄、相机时间对齐、实车惯性和地面抓地仍需验证。66 项相关测试通过。

## 0.14.0 什么时候该接管回推

**[整片回推对抗与离线建议器](mini_lane.md)**　GPU 跑完 5,760 个常规实例与 3,840 个金球实例，含复本。954 个共同有效起点，两套重摆中，对齐门中线比原策略净增 24 / 26 胜，按己色模板净增 19 / 23 胜。中线在执白、面对突袭时回退，且持续近身施力的局数增加。在 318 个棋阵留出起点中，[随机森林建议器](mini_lane_advisor.py)建议接管 105 次，净增 9 / 6 胜。区间均跨零，维持离线验证。正式计分只认己方门内的有效己色棋，异色入门没有自动扣分。

**[对手已横穿](../rival_vision/cross_replan.md)**　900 ms 决策时，12 条允许再试一拍的合成记录中，继续沿原路一拍再清零，相比立即清零仅多接近旧路点 11.15 mm。强制延长三拍时，16 条改路记录中有 2 条触及 294 mm。保留原改路和近身保护。

**[开局一直没有定位](../rival_vision/cross_nofix.md)**　起始间距 475 mm 的两条轨迹里，600 ms 发零速仍保留约 34～40 mm 保护余量。750 ms 停车后仍可能被折返车侵入保护区。只在该次起步速度、时序和两档制动假设下成立，后续应在合成闭环中检测减速后能否重获定位。固定板、轮材、短拨与涵道的取舍不变。

## 0.13.0 先选整片，再验证实际动作

**计分更正**　[当时九条路线的试验](../rival_vision/plate_choice.md)使用“红棋价值减白棋价值”的策略偏好。此前误称其为常规赛净分。52 个合成换位场景的 −120、+374、+276 仅供复查旧目标。按[同色入门规则重新计分并选路](../rival_vision/plate_rules.md)，直推、含同源模板、去掉同源模板分别为 852、1016、928。它们都是 5400 ms 时的单门快照。

**看得更准后有没有动**　[三种棋子记忆各自闭环](../rival_vision/plate_loop.md)。碰板后位置与带阵营符号的分值同时正确从 270 提至 683 次，共 1050 棋次。尽管网络推荐发生变化，四种棋阵的原路线仍在执行，速度和入门时刻相同。4050 ms 红门内的红棋分数依次为 9、9、11、0。

**对手已横穿**　[逐拍查看位置与请求](../rival_vision/results/cross_drive/replay.html) · [24 条轨迹复核](../rival_vision/cross_drive.md)。600 和 750 ms 对手已让出原路，旧定位仍使局部控制请求横移。逐拍检查后允许短暂直行，在 600 ms 放行的折返组中，至 900 ms 从横移 35.63 mm 变成前移 35.63 mm。但当拍已提交另一条路线。接下来需同时比较候选路线和提交期限，保持随时制动的能力。真实双摄、惯性和里程误差仍待实测。

**制动与回防**　[四向制动力 15,360 局 GPU 对抗](mini_grip.md)沿用上轮首次相位的 960 个开局。原动力换向清零净增 70 胜，四向制动上限降至 80% 后净增 21 胜，扰动组净少 6 胜。先做[四向制动实测](../hardware_v3/brake_fit/grip.md)，不改固件。[短拨额外等待](../hardware_v3/coast/station_wait.md)达到 600 ms 档时已与固定板同为 54/96，达到 1200 ms 档时回位准备中位节时为零。维持固定板和 640 mm 站位优先。

在项目根使用现有虚拟环境，下面的常用复算不需要连接相机或底盘。完整推理、像素核验及重建方式见各报告。

~~~powershell
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
& $py -B -m rival_vision.plate_shuffle --time
& $py -B -m rival_vision.plate_transfer
& $py -B -m rival_vision.plate_net
& $py -B -m rival_vision.cross_drive rival_vision/results/cross_drive/matches
& $py -B -m strategy_v2.mini_grip_score
& $py -B -m pytest -q -p no:cacheprovider hardware_v3/coast/test_station_wait.py
~~~

## 0.12.0 软件联调

**先看[碰棋双摄复盘](../rival_vision/results/consumption/push_view.html)**。页面默认左边为原策略记忆，右边为推板接触推演。拖动到 750 和 900 ms，查看先碰到的五枚棋如何离开后摄、原记录如何滞后。[视觉复核](../rival_vision/push_memory.md)还覆盖另外 12 条合成轨迹。最后四条共 644 次观测，位置和正负分值都对的次数从原槽位 191 次增至独立估计 476 次。把新位置只填回原有槽位，位置匹配从 242 增至 334，独立估计为 503。棋值记错方向的风险集中在近排盲区，不能用该结果替代真实双摄闭环。

**何时让出进场路线**　[旧试验按棋阵复核](mini_influence.md)显示，旧路无预计得分棋才切换，两轮各增加的 2 胜都容易被单个棋阵改变。13 条新轨迹中有 33 拍沿用对手历史位置，此时对手在车的另一侧，未触发近端绕行。继续按[横穿专项](mini_cross.md)保留近端避让。下一项优先在同一时段让对手横穿、棋子进入盲区并施加里程误差，检查原来已丢弃的棋子何时可以恢复到可选路线里。

**底盘执行**　[15,360 局 GPU 金球](mini_pulse.md)固定 960 个开局，比较八种反馈与下位机采样处理和两种主机心跳相位。完整反馈时，换向轴清零一个 10 ms 采样周期分别净多 70、74 胜。主比较为连续漏反馈两次，分别净少 16、净多 9 胜。两相位共用棋阵，不与之前的 +54 胜累计。换向作为优先实测项，维持保活和超时保护。没有改固件或提高实车调试速度。

**送棋后回哪里**　[第一次碰板](../hardware_v3/coast/deflect.md)不等于拦截成功。[开局信息](../hardware_v3/coast/incoming_choice.md)不足以提前选推法，等两帧确定内切再[临时横移](../hardware_v3/coast/incoming_track.md)没有收益。[提前选定站位](../hardware_v3/coast/incoming_station.md)后[换线路复核](../hardware_v3/coast/station_probe.md)，以左门为例，车心目标由 (750, 1000) 改为 (640, 1000) mm，固定推板由 36/96 到 54/96。同站位短拨 56/96，独有 12 次、损失 10 次。先用固定板验证站位，暂不投入涵道或改装。

### 复核

以下命令从项目根目录依次运行。使用现有的策略虚拟环境。逐项重建步骤和限制见各报告。新增回放在 Windows 下按像素哈希检查，页面的全键盘与播放测试使用 Node.js。

~~~powershell
python -B -m strategy_v2.mini_pulse_score strategy_v2/results/mini_pulse
python -B -m rival_vision.push_view --check
python -B -m rival_vision.push_quality
python -B -m rival_vision.push_routes
python -B -m pytest -q hardware_v3/coast/test_incoming_station.py hardware_v3/coast/test_station_probe.py
~~~

在 0.11.0 清单上，策略增加 `test_mini_influence.py` 和 `test_mini_pulse.py`，短拨增加 `test_deflect.py`、`test_incoming_choice.py`、`test_incoming_track.py`、`test_incoming_station.py` 和 `test_station_probe.py`。底盘与策略共 471 项。视觉增加 `test_contact_view.py`、`test_push_memory.py`、`test_push_view.py`、`test_push_trials.py` 和 `test_push_routes.py`，共 206 项。合计 677 项分组通过。Windows 合跑曾两次出现原生访问异常，分别在 CSV 读取和 Warp 初始化查询处理器名称时。未确认根因，后续缩小进程内分组，提前读取处理器名称并设置 `PYTHONMALLOC=malloc` 后按组核对。没有跳过出错位置的测试。

## 0.11.0 历史对照

**0.11.0 动态双摄**　[直接打开双路复盘](../rival_vision/results/consumption/clock_view.html)。选择完整反馈或漏帧，按 10 ms 查看策略请求、下位机采值、平滑目标和积分车位。[移动相机与真实 ONNX](../rival_vision/moving_view.md)经过[保活检查](mini_heartbeat.md)与[串口采样闭环](../rival_vision/moving_clock.md)后，白方仍在 750 ms 切换，但两条路线实际产生不同平滑目标的时刻为 1360 ms。连续漏两帧反馈时推迟至 1510 ms。合成场景只覆盖接触前自由运动。

**0.11.0 决策**　[两轮推棋段复核](mini_fork.md)在相同观测下试算旧路线和新冲刺，使用保留推棋候选的试验基线。1920 个配对开局，8 种规则，共 15,360 局。旧路线无预计得分棋时才切换，两轮各多赢 2 局，区间均跨零。有预计得分棋时切换，首轮少赢 17 局，复验多赢 25 局。继续保护在推的棋，不把额外切换规则接入车端。

**0.11.0 回防**　[连续首触几何](../hardware_v3/coast/intercept.md)显示短拨后更早向外侧移动可以接到一部分向外斜穿的来棋，也会漏掉部分向内切入的来棋。只评估几何机会，尚无真实拦截率。下阶段优先用带方向的来棋对照碰后响应和回位窗口，并把实测反馈时标和各向停止行程带回仿真。

**0.11.0 复现**　项目根目录用现有 Python 环境运行以下归档复算。沿用 0.10.0 的分组，底盘与策略增加 `hardware_v3/coast/test_intercept.py`、`strategy_v2/tests/test_mini_heartbeat.py` 和 `strategy_v2/tests/test_mini_fork.py`，共 410 项。视觉增加 `rival_vision/` 下的 `test_moving_view.py`、`test_moving_clock.py` 和 `test_clock_view.py`，共 177 项。两个进程依次通过。复盘页面的交互测试使用 Node.js。

```powershell
python -B -m strategy_v2.mini_fork_score strategy_v2/results/mini_fork
python -B -m strategy_v2.mini_fork_verify strategy_v2/results/mini_witness --score
python -B -m rival_vision.moving_clock rival_vision/results/consumption
```

**0.10.0 切换保护**　`mini-commit-0.10.0` 完成[进场切换和推棋保护的两轮 GPU 试验](mini_commit.md)。两轮各 960 个配对开局，允许在推棋阶段强制切换，比保护推棋各少赢 21 局。学习选择器在新棋阵上从 456 胜变为 466 胜，固定条件多 13 胜，扰动条件少 3 胜。保留原切换逻辑，优先验证上一轮允许额外推棋候选的方案。

**看执行效果**　[切换头诊断](../rival_vision/commit_trace.md)区分新定位、网络前向和复用提议。[同图回放](../rival_vision/commit_playback.md)成功换技能后未改变速度。把两条已提交路线分别带入[进场运动试验](results/mini_commit_motion.json)，调试预算下首次速度差出现在 1.05 至 1.35 秒之后。后半段是给定起步状态下的车位回送，没有实时相机和棋车接触。

**短拨与底盘**　[84 条短拨与固定板轨迹](../hardware_v3/coast/cover.md)把假设的 150 ms 准备和离板后等待计入同一回防时钟。换向清零条件下额外等 600 ms，虽仍有 472.5 ms 中位节时，却错过了示例中的 900 ms 截止时间。[历史计数审计](mini_arrival.md)已扣除六份旧档首球后的送达，旧换向只给上下界。新对抗另存末拍前计数。

**本机回归**　分进程运行，底盘与策略 371 项，视觉 166 项。沿用 0.9.0 的分组并追加[新测试文件](mini_commit.md#复核路径)。新软件可在本地重放和仿真，未向实车发指令。

**0.9.0 规划复验**　`mini-plan-0.9.0` 在本机 GPU 用两套新棋阵完成[推棋路线筛选与独立复验](mini_plan.md)，共 15,360 局金球。仅放宽推棋段的静态占位限制，保留严格进场检查和原横移，独立复验从 468 胜增至 503 胜，差值 +3.65 个百分点，95% 区间 [+1.35, +6.25]。优先用 [CPU 试验类](mini_push.md)做离线对照。 [打开 469 局首次受阻路线](results/mini_routes/view.html)。

**视觉到执行**　[合成双摄回放](../rival_vision/plan_evidence.md)新增 `--trace-plan`，同时记录候选和实际路线。白方仅放宽推棋段后有 12 拍从提议 9 号转为 10 号，控制器仍执行原 0 号。[两色对照](mini_push.md)使用真实 ONNX，未向底盘发帧。待实拍核对切换信号、定位延迟及航点进度。

**制动与避让**　[停车后段](mini_brake_tail.md)复核到车速低于停止判据。450 mm/s 接近、160 ms 才采到零速、驱动系数 1.15 的合成失联组，等待结束时未接触，之后 190 条未放行分支中有 113 条在停稳前接触。保留近端横移和原厂平滑，先实测采样时刻与四向停止行程。

**0.9.0 回归**　底盘与策略 335 项、视觉 122 项分进程通过。按[原分组](mini_yield.md#分进程回归)及下文 0.8.0 的追加项，另测 `strategy_v2/tests/` 下的 `test_mini_anchor.py`、`test_mini_brake_tail.py`、`test_mini_plan.py`、`test_mini_plan_verify.py` 和 `test_mini_push.py`，以及 `rival_vision/` 下的 `test_plan_evidence.py` 和 `test_push_playback.py`。

**横穿复核**　`mini-cross-0.8.0` 在本机 GPU 完成[八种条件的 7,680 局对照](mini_cross.md)。对手让开且未来 280 ms 仍有净空的 64 个避让拍，来自 960 个开局中的 45 局。仅修正滤波重复更新，新增和损失的胜局各 13 局。没有一组改法能确认提升胜率。保留原横移。

**横穿复现**　用[双摄录像](../rival_vision/route_evidence.md)的 `--trace-route` 核实上次定位的曝光时刻与执行时的模型年龄。要按真实曝光时刻处理金球，另加已有的 `--timed-gold`。用[横穿反例](mini_cross_demo.md)检查为何相同观测下应防备折返。[制动对照](mini_reach.md)显示车身仍可能在等候期间进入对手范围，尚未把等待动作设为默认。

**位置通道**　`mini-signal-0.7.0` 在本机 GPU 上完成两轮各 960 个配对开局、每个开局八种条件的金球仿真。[对手输入对照](mini_signal.md)中，有 307 局因屏蔽对手改变速度，其中 274 局到第一次换速时，航点坐标差都未超过 1 mm。屏蔽使持续顶推风险从 7 局升到 53 局。保留完整定位后，[四种避让对照](mini_yield.md)中原厂平滑下停车比横移多赢 21 局，无告警胜局仅多 3 局，暂不更换控制器。

**0.8.0 回归**　底盘与策略 238 项、视觉 102 项分进程依次通过。在[原分组](mini_yield.md#分进程回归)的 `$drive` 追加 `strategy_v2/tests/test_mini_cross.py`、`strategy_v2/tests/test_mini_cross_demo.py` 和 `strategy_v2/tests/test_mini_reach.py`，在 `$vision` 追加 `rival_vision/test_route_evidence.py` 和 `rival_vision/test_route_archive.py`。上轮同一个 Windows Python 进程中曾出现两次原生访问异常。已修正临时记录器延迟释放会话引用的问题。本轮按原顺序追加新测试，在同一进程中复测一次，340 项均通过，用时 112.63 秒。原生异常的原因未定位。

**回放与实测**　[策略前向记录](../rival_vision/policy_trace.md)区分定位投递、网络调用、正在执行的技能与请求速度。[同画面双路回放](../rival_vision/paired_fix.md)中，虽有 13 次新图各匹配 14 个棋心，对手在另一侧时仍没有换速。场景使用合成画面和真实 ONNX 推理。实车应优先采集双方争同一批棋、对手横穿推棋路线以及离开视野后的连续画面。

**换向复验**　`mini-gmr-0.6.0` 根据[本地 D/GMR 参考固件](../hardware_v3/electronics/gmr.md)加入 100 Hz 目标更新和串口时序。[首次筛选](mini_gmr.md)中，完成即检查并在换号轴给一次零目标比原厂平滑即检查多赢 63/960 局。[两轮新对照](mini_yield.md)合计只多赢 54/1,920 局，配对胜率差的区间跨零。尚未修改下位机。

**回位和对手**　[加入原厂目标平滑](../hardware_v3/coast/gmr_return.md)后，返程每 40 ms 更新的固定板完成全部工况，优先于 150 ms。换向清零需要单独验证，不能假定主机发一帧零就可以精准覆盖一个 10 ms 采样。新实验开局 1.2 秒内仍未确认对手，[逐条定位与实际动作](../rival_vision/reaction.md)要分开核对。金球合成片段中 9 个通过门控的定位对应速度都与前一次成功预览相同，不能据此声称有针对性反应。

**原时序试验**　`mini-timing-0.5.0` 的[单相位对照](mini_delivery.md)中完成即检查多赢 46 或 43 局。按额外排队应保留源决策相位重算后改为 44 或 41 局，详见[复核](mini_gmr.md)。这组数据没有原厂目标平滑。用[同钟日志](../hardware_v3/stop/dispatch.md)测首发等待，保活重发单独统计。

**回防和视觉**　[固定板的回位对照](../hardware_v3/coast/return_study.md)中，仅把返程航点跟随更新从 150 ms 缩至 40 ms，理想反馈下回位停稳的中位时间减少 535 ms。短拨还需[单棋原片核验](../hardware_v3/coast/goal_check.md)。[双摄合成回放](../rival_vision/closed_loop.md)显示常规赛投递的 13 组图中，策略只实际使用 11 组。不可用投递率代替策略用帧率。

**上轮对照**　`mini-optics-0.4.0` 在 720 个开局中，前后双摄无额外排队赢 389 局，只有首拍停顿赢 386 局，持续多排队 150 ms 赢 244 局。两轮都是单方受限金球仿真，棋阵不同。[对照数据、局限与复现](mini_race.md)

**车到后先留证据**　固定板原轮和硅胶轮用[同一俯拍曝光复算位置与载荷](../hardware_v3/stop/README.md)。堵转保留为失败记录，不能当作零停距通过。前后摄在观察模式下保留各自曝光时刻，金球试验可启用 `--timed-gold`，用[分段时序](../rival_vision/shadow_eval.md)定位排队。查车轮响应还需同钟的底盘发包、反馈和独立地速。没有同步载荷证据时，仍记录推进效果，暂停不等载荷的速度或制动比较。

## 第一次打开项目

- [四向驱动和制动辨识](../hardware_v3/brake_fit/identify.md)　每个方向分停车与反向，原轮与硅胶轮至少 24 对独立空载试次。另用带载记录复核推棋表现，有实测前不改变仿真参数。

- [麦轮受限金球自博弈与速度扫描](mini_league.md)　新策略与原 PPO 在相同起点对打固定对手。分开看速度预算、追踪方式和对手执行能力。

- [整场结果和原始数据](results/mini_motion/score.json)　下方复算只需 Python 和 NumPy。无需权重、CUDA 或串口。结果对应本地 feat/mini-execution 分支的首次联调。
- [双摄在线观察](../rival_vision/live_shadow.md) · [录像与运动日志回放](../rival_vision/closed_loop.md)　采集中实时记录对手轨迹和策略建议。事后用同钟录像、定位和底盘反馈核对心跳。常规末段只输出建议，不自动接管。
- [对手轨迹与失联恢复](../rival_vision/shadow_eval.md) · [带载制动复核](../hardware_v3/brake_fit/grip.md) · [无动力滑行原片核验](../hardware_v3/coast/validate_window.md)　按开机时钟、试次和曝光逐项核对。缺失数据不补成实测。
- [轮组与四向验证](../hardware_v3/brake_fit/grip.md) · [原轮和硅胶轮空表](../hardware_v3/brake_fit/grip_template.csv) · [短拨试验](../hardware_v3/coast/short_play.md) · [底盘到货记录](../hardware_v3/mini_intake/README.md) · [规则和硬件复核](../赛题一改装与实验复核.md)

从 E:\guangdian 运行。下例使用项目已有环境。所有试验都在本机执行，未向外部服务器投递。

```powershell
$py = ".\.venv-strategy-gpu\Scripts\python.exe"
& $py -B -m strategy_v2.mini_cross_score strategy_v2/results/mini_cross
& $py -B -m strategy_v2.mini_cross_demo
& $py -B -m strategy_v2.mini_reach --rescan
& $py -B -m strategy_v2.mini_cross_stop
& $py -B -m strategy_v2.mini_signal_score strategy_v2/results/mini_signal
& $py -B -m strategy_v2.mini_yield_score strategy_v2/results/mini_yield
& $py -B -m strategy_v2.mini_replication
& $py -B -m strategy_v2.mini_score strategy_v2/results/mini_motion
& $py -B -m strategy_v2.mini_score strategy_v2/results/mini_motion --stages
& $py -B -m strategy_v2.mini_league_score strategy_v2/results/mini_league/holdout
& $py -B -m strategy_v2.mini_speed_score strategy_v2/results/mini_league
```

## 一、把底盘真实指令约束接入模拟

之前的仿真限制平移速度模长，车端执行器则会把前后、横移与纠偏合并计算。新[执行层](mini_motion.py)从车端 [body_velocity 与 tx](../hardware_v3/electronics/chassis_link.py)复现零航向误差时的速度限制和 1 mm/s 取整。仿真模型只支持车头固定且与场地轴对齐。车端航向纠偏、反馈延迟、电流保护、轮滑和载荷变化仍需实测。实际车端保持原有 0.30 m/s 调试预算。0.65 m/s 是接口配置上界，未授权实车提速。

- 等比例缩放保持方向，可对照 [WPILib 麦轮限幅](https://github.com/wpilibsuite/allwpilib/blob/v2025.3.2/wpimath/src/main/java/edu/wpi/first/math/kinematics/MecanumDriveWheelSpeeds.java)。开局候选采用 [JAXopt 的 L1 球投影](https://github.com/google/jaxopt/blob/main/jaxopt/_src/projection.py)二维形式，超限时找距离原向量最近的可执行速度。只试前 20 拍，之后恢复等比例。候选可能改变行进方向。
- [全量对照](results/mini_motion/wire.json)取 G19 留出组本方 PPO 有效时刻 99,817 个，含 99,706 个非零请求。两档共 199,634 次 CPU 比对，两个平移分量最大偏差均为 0 mm/s。GPU 入口另用两档共 12,842 个抽样输入核验真实编码输出。固定方向的四种旋转在单元测试里分别验证。结果指进入物理执行环节前的平移命令。
- 新入口只在当前仿真实例、当前对局内接入。原来仿真的横向能力上限、扰动延迟和动力学保留。仅改变本车，对手沿用原仿真执行器，故是单方受限压力试验。新接口未改变封存的旧实验和默认比赛控制器。

## 二、GPU 对照结果

本机 RTX 4060 Laptop，MuJoCo Warp 4.0.1，Warp 1.17.0。固定参数和随机扰动各 24 个新布局，每布局对 PPO、BR2、BR3、raid，双方各打一轮。三个方法再加一次等比例重复，共 1,536 个常规赛模拟和 1,536 个金球模拟。金球重布棋，同起点对应棋阵编号加 800,000，仅常规平局时并入。金球仍平单列，未按未知检录质量判胜。固定样本 63300000、BR3、红方、投影支在终场静止检查中返回健康位 16，整组排除。所有方法共用 383 个有效整场起点。

| 本车执行方式 | 常规胜 / 平 / 负，383 | 独立金球胜 / 平 / 负，384 | 整场胜 / 平 / 负，383 | 整场有本方接触预警 |
|---|---:|---:|---:|---:|
| 旧仿真，仅作参照 | 136 / 175 / 72 | 220 / 0 / 164 | 243 / 0 / 140 | 110 |
| 按车端轮速等比例，0.65 | 130 / 193 / 60 | 188 / 0 / 196 | 228 / 0 / 155 | 133 |
| 同一轮速，开局三秒改投影 | 133 / 151 / 99 | 179 / 1 / 204 | 212 / 1 / 170 | 89 |

按布局整组在各域内自助重采样 16,384 次，两种整场比较各用 97.5% 双侧区间。等比例相对旧仿真多赢 71、丢掉 86，差 −3.92 个百分点，区间 [−14.10, +6.01]。投影相对等比例多赢 79、丢掉 95，差 −4.18 个百分点，区间 [−15.63, +7.31]。两项均跨零。预警为仿真记录，不直接换算违规。常规赛核对重复支每拍位置、速度和指令，金球核对重复支终局、计分时刻、动作统计等，两项各 384 个重复对照均一致。重复对照不进入样本量。

**策略含义**　投影多赢三场常规赛，却减少了 42 场平局，败局增加 39 场。以完整比赛判断，暂不启用全开局投影。与旧仿真相比，等比例受限后对 raid 的整场胜局从 61/96 降到 50/96，对 BR2 则从 58/96 到 59/96。下一轮值得单独对照对手抢边清门时的返程耗时。对手名称仅供赛后分组，不能输入车端控制器。新战术应利用摄像头观测到的运动、己车距门与实测制动时间，并用另一批布局复验。

[金球数据](results/mini_motion/gold/protocol.json) · [常规赛数据](results/mini_motion/whole/protocol.json) · [金球驱动](mini_duel.py) · [完整常规跟踪](mini_whole.py) · [配对计分](mini_score.py)。常规赛用原 read 局部策略和 102、105、111 秒的完整复判。对车观测使用仿真追踪，金球我方用模拟相机。该胜率不包含真实相机推理和通信失效。

### 哪一段最值得继续练

用 `--stages` 交叉复算常规和金球。两个赛段完全重置，沿用相同布局配对、对手、己方颜色和有效样本。表内为整场胜局，横向只切换常规平局后的金球执行方式。重组没有增加比赛样本。旧仿真列只用于诊断，对手在两阶段之间不会学习。

| 常规执行方式 | 常规直接胜 | 进入金球 | 金球旧仿真 | 金球等比例 | 金球前三秒投影 |
|---|---:|---:|---:|---:|---:|
| 旧仿真 | 136 | 175 | 243 | 223 | 221 |
| 等比例 | 130 | 193 | 250 | 228 | 233 |
| 前三秒投影 | 133 | 151 | 229 | 205 | 212 |

**全场优先练金球第一推。** 保持常规等比例，金球从旧仿真换成等比例，整场净少赢 22 场。保持金球等比例，常规从旧仿真换成等比例，整场净多赢 5 场。两个落差取决于固定的另一阶段，不能直接把它们当成各自的独立贡献。只把金球前三秒换投影，整场比全程等比例多赢 30 场、丢掉 25 场，净增 1.31 个百分点，97.5% 区间 [−5.22, +8.33]，有一局金球仍平。这是看过结果后的探索，未在新样本独立确认。

**对抢边清门要保留常规赛专项。** 同样 96 个起点，旧仿真常规 32 胜、45 平、19 负，等比例 21 胜、59 平、16 负。两者都从各自的平局再拿 29 场，但进入金球的局不同。固定等比例金球，只换常规从旧仿真到等比例，整场 58 胜降到 50 胜。下一步分开记录抢先推入、被清空和回防迟到的时刻，避免把所有平局都归因于回防。当前逐局表无法判断过程中哪次接触导致丢分。

## 三、车端、轮胎与回防

**视觉**　同一批合成前后图、主机单核计时、三轮轮换顺序。两路都追对手，只轮换棋子识别时，常规赛图像处理 P95 的三轮中位数从 177.1 降到 118.9 ms。另一批轮换对照中，决策错峰 50 ms 后，曝光到新图指令预览的 P95 中位数从 254.8 降到 154.8 ms。金球从 250.9 降到 150.9 ms。每侧棋子采样频率降低，不看的一侧不作空场清除。两项先作为实拍对照，不能外推 Pi 5 或实际识别率。[双路和轮换](../rival_vision/results/loop_bench.json) · [错峰](../rival_vision/results/loop_phase.json)

**在线观察**　版本 `mini-shadow-0.2.0` 在现有 Pi 采集链增加原图回调，图像推理和战术决策分别在线程中运行。本机按时钟投递合成图时，常规和金球各处理 14 对，分别有 10 次对手新定位。新图曝光到建议完成的 P95 分别为 178 和 162 ms。两局均未漏掉决策拍，但断图时会输出停止。定时演示使用内存图像，时延与磁盘回放应分开看。另用可控时钟逐拍对比两条链的动作。[逐拍记录](../rival_vision/results/live_probe.json) · [按曝光与决策分别计算的位置误差](../rival_vision/results/shadow_accuracy.json)

**轮组**　先在隔离台架完成失能、停机和拒绝自动重启检查。四个测面各对照空载、1、5、15 棋正向停车和空载反向，合计每轮 20 对。单次实测必须有同批次、独立标定的编码器换算、有效车载反馈和同步俯拍。带棋另核对阵型、独立见证和推进数。空载以实测入段地速初始化模型，给出停车、反向 150/300 ms 的有符号位移残差。先区分轮滑、驱动跟不上和偏心漏棋，再判断软轮。项目内未找到真实配对记录，暂不判断抓地不足。不开启涵道项目。

**回防**　门口防守目标距端墙 440 mm 用固定板。前出目标 750 mm 时，直接试 100–300 mm 快拨会漏掉 5/27 组。采用完整入区余量约束后，在这三个距离中仅保留距门前线 100 mm、中央无遮挡单棋的研究候选。该组 81 种误差组合两种方式均成功，扣除假设 150 ms 的准备时间后，短拨回位中位快 1.49 秒。实车能否给出假定离板状态、棋是否保持贴地及赛区认可均待验证。[独立误差组合](../hardware_v3/coast/release_window.json)

## 四、复现和资产

首次重跑用空闲输出目录。复算存档可以重复执行。仿真输出不会覆盖已有实验。版本 `mini-league-0.3.0` 下方回归测试合计 120 项通过。

```powershell
& $py -B -m strategy_v2.mini_check_wire
& $py -B -m strategy_v2.mini_duel tmp/mini_match/gold --layouts 24
& $py -B -m strategy_v2.mini_whole tmp/mini_match/whole --layouts 24
& $py -B -m strategy_v2.mini_score tmp/mini_match
& $py -B -m rival_vision.closed_loop --demo --measured --alternate-chess --phase-ms 50 --out tmp/mini_loop.json
& $py -B -m rival_vision.live_probe tmp/live_observer.json --alternate-chess --phase-ms 50
& $py -B -m rival_vision.shadow_eval rival_vision/results/live_probe.json --probe --out tmp/shadow_accuracy.json
& $py -B -m hardware_v3.coast.release_window
& $py -B -m hardware_v3.coast.validate_window
& $py -B -m pytest -q -p no:cacheprovider hardware_v3/brake_fit hardware_v3/coast/test_short_play.py hardware_v3/contact_fit/test_width.py hardware_v3/electronics/test_chassis.py rival_vision/test_closed_loop.py strategy_v2/tests/test_mini_motion.py rival_vision/test_live_shadow.py hardware_v3/field/test_field.py hardware_v3/field/test_d54.py hardware_v3/coast/test_validate_window.py rival_vision/test_shadow_eval.py strategy_v2/tests/test_mini_league.py
```

- 项目基线 c81474f。原始模型和大文件沿用本机目录。全量指令复核需要 results/g19/test 下的 fixed 和 noise 两份 ppo.npz 与对应摘要。重跑 GPU 需要本机原环境和协议文件列出的 PPO、PSRO、flow、pulse、reserve 等权重，保留原文件换行与内容，旧引擎会检查源码和依赖版本。
- 视觉闭环需要 vision_net 的 xiangqi11n.onnx、rival_vision/results/paired_cut、strategy_v2/results/whole294 下的 mini294_full_lab.zip 和 bundle.json。实拍还需要相机内参、棋顶平面标定、每路相机在车身坐标系中的光心位置、相同开机时钟下的位姿和反馈。演示图与跟踪测试只验证数据通路。
- 单车演示的速度预算为 0.30 m/s。结果文件只作分析。安全联锁、底盘控制、电源和赛区规则需另行实物验收。
