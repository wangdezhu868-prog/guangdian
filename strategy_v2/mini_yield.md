# 对手挡住路线时，横移、停车还是减速

**先保留完整跟踪和原横移。** 在原厂目标平滑的 960 个配对开局中，遇阻时把速度请求改成零，比横移多赢 21 局。固定参数只贡献 1 局，扰动条件贡献 20 局。排除有仿真告警的胜局后只多 3 局。停车适合做第一组制动对照，目前没有依据把它设成默认动作。

[原始数据](results/mini_yield/) · [分组和区间](results/mini_yield/score.json) · [前一轮对手输入对照](mini_signal.md) · [原厂目标平滑](mini_gmr.md) · [四向实车测试](../hardware_v3/brake_fit/grip.md)

## 保持同一触发条件

在本机 GPU 上先复跑上一轮扰动域首批的完整跟踪组，核对 240 条共有字段。新棋阵从 78100000 和 78200000 开始，两域各 60 个，对 PPO、BR2、BR3、raid 四种固定对手交换两边起点。每个开局有两种执行器和四种避让动作，共 7,680 局，全部有效。每局用 294 mm 四面固定推板、锁航和 0.65 m/s 轮速预算。相机观测为仿真几何，沿用上一轮的策略、心跳、串口与扰动设置。PPO 每 300 ms 选动作，执行层每 150 ms 更新一次。

各组一直保留前后摄对手跟踪。按[现有技能执行代码](skills.py)的判断，要求估计有效、距更新不到 1.5 秒、朝对手靠近，并且前进路线与对手中心两轴各扩展 328 mm 的方框相交。前视长度取下一航点距离与按当前请求速度前进 0.28 秒的距离中较短者。每次干预前都核对原横移请求。只改本方本次执行结果。相同执行器下，四组的首次定位、首次触发拍、触发时技能和可见标记必须一致。始终未触发的对局必须逐项一致。此后双方可随动作独立演化。

| 遇阻处理 | 数据列名，原厂 / 单轴清零 | 改动 |
|---|---|---|
| 原横移 | lag / zero | 保持原避让，横移速度至多 0.38 m/s，受边界限制可换轴 |
| 请求停车 | late / zero_stop | 这拍将两轴请求设为零，仍有目标平滑和运动惯性 |
| 按接近时间减速 | approach / zero_approach | 沿原方向按进入方框时间与 0.28 秒之比限速，比例截到 0 至 1 |
| 横移后提前更新 | refresh / zero_refresh | 保留本拍横移，令路线在本拍到期，下一拍可重算，不额外调用 PPO，也不保证换路线 |

减速借鉴 [Nav2 Collision Monitor 的 processApproach](https://github.com/ros-navigation/navigation2/blob/main/nav2_collision_monitor/src/collision_monitor_node.cpp#L568-L590)。[本项目实现](mini_yield_kernel.py)只在原条件触发后，按固定航向和静止的对手估计位置求直线进入方框的时间。没有实测轮胎制动曲线或对手加速度。停车和减速都保留原路线最迟 0.45 秒后更新的约束。这里的 late 是停车，与对手输入试验的同名列含义不同。

## 结果

每行分母 960。区间为同一执行器内相对横移的配对胜率差，单位为百分点，按域分层、以整张棋阵为单位重采样 16,384 次，取 95% 百分位区间。多组比较用于探索。无告警胜局按原分母统计，并未从分母中删去难局。

| 目标处理 | 遇阻 | 获胜 | 胜率差及区间 | 无告警胜局 | 告警局 | 接近风险局 | 连续顶推 ≥600 ms |
|---|---|---:|---|---:|---:|---:|---:|
| 原厂平滑 | 横移 | 415 | 基线 | 404 | 30 | 72 | 10 |
| 原厂平滑 | 停车 | 436 | +2.19 [−0.42, +4.79] | 407 | 50 | 77 | 13 |
| 原厂平滑 | 减速 | 410 | −0.52 [−3.44, +2.29] | 395 | 41 | 79 | 11 |
| 原厂平滑 | 提前更新 | 403 | −1.25 [−3.96, +1.46] | 387 | 38 | 73 | 12 |
| 单轴清零 | 横移 | 456 | 基线 | 435 | 50 | 94 | 16 |
| 单轴清零 | 停车 | 459 | +0.31 [−2.50, +3.13] | 431 | 43 | 75 | 11 |
| 单轴清零 | 减速 | 450 | −0.63 [−3.33, +2.08] | 421 | 53 | 92 | 12 |
| 单轴清零 | 提前更新 | 462 | +0.63 [−2.29, +3.54] | 439 | 39 | 81 | 11 |

- 原厂组仅 326 局触发，停车相对横移有 57 局由未胜变胜，36 局由胜变未胜。停车不保证立刻停稳。接近风险、告警和持续顶推取全局统计，不能假定都发生在触发瞬间。仿真裁判按 150 ms 检查，接近和顶推按 5 ms 采样，详见[指标定义](mini_gmr.md)。这些都不能直接认定真实犯规。
- 原厂和清零两组分别有 67/326 和 56/336 局在首次避让时原始可见标记为零，使用仍有效的历史估计。标记为一时也可能沿用上一帧。实车先核对最后一次曝光、相对位移和机体实际减速度，尤其是对手横穿后已经让出路线的情况。
- 清零时提前更新的胜局数最高，较同执行器原横移只多 6 胜，区间跨零。不能把更换执行器和改路线两项的合计差都归给提前更新。两种执行器中均无可靠证据表明某一避让动作更好。

## 单轴清零还值得测吗

只比较完整对手跟踪、原横移、完成即检查的组。新两轮的原厂与清零分别是 lag 与 zero，最早筛选实验对应 ready 与 zero_ready。清零指下位机对换号轴给一个 10 ms 的零目标，尚无实车或实际固件验证。[合并脚本](mini_replication.py)逐批核对记录、引擎、视野几何与公共源码摘要，排除复跑基线，用同一域、同一相位序号的各轮棋阵一起重采样。

| 样本 | 原厂胜 | 清零胜 | 配对胜率差及 95% 区间，百分点 | 无告警胜局 | 连续顶推局 |
|---|---:|---:|---|---|---|
| 仅两轮新棋阵，1,920 开局 | 885 | 939 | +2.81 [−0.47, +6.09] | 865 → 906 | 17 → 20 |
| 含首次筛选，2,880 开局 | 1,318 | 1,435 | +4.06 [+1.22, +6.88] | 1,283 → 1,377 | 22 → 30 |

首次筛选多赢 63 局，后续两轮分别多赢 13 和 41 局。合并结果包含最初用来挑选候选的棋阵，不能当作独立复验。优先在实车测原厂平滑下正反向换速的等待和停距，再决定是否值得试清零。保留硬件、固件和控制保护的现状。

## 复算

项目根目录运行。前两项只读取已保存的记录。

```powershell
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
& $py -B -m strategy_v2.mini_yield_score strategy_v2/results/mini_yield
& $py -B -m strategy_v2.mini_replication
& $py -B -m pytest -q -p no:cacheprovider strategy_v2/tests/test_mini_yield.py
```

使用原本机环境和权重重新对抗时提供不存在的目标目录。中断后加 `--resume`，程序校验已写批次再续跑。已有计分文件时去掉 `--save` 以复核。

```powershell
& $py -B -m strategy_v2.mini_yield tmp/yield
& $py -B -m strategy_v2.mini_yield_score tmp/yield --save
```

## 分进程回归

底盘与策略 205 项、视觉 85 项分进程串行通过。完整集合在同一个 Windows Python 进程中运行两次，先后在 ONNX 推理和读取模型文件时遇到访问异常。单独回放的逐帧结果与归档一致。异常根因未定位，不能据此判断长时实车稳定性。两轮 GPU 对抗与计分均已正常结束。

以下为本机项目根的分组方式，使用原环境、Ruckig、机器上的模型和仿宋字库。本次实测另用本机临时启动器限制到一个逻辑核。两次 pytest 调用独立，第一组结束后再跑第二组。

```powershell
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
if (Test-Path tmp/mini_ruckig) { $env:PYTHONPATH = (Resolve-Path tmp/mini_ruckig).Path }
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONUTF8 = '1'
$drive = @(
    'hardware_v3/brake_fit'
    'hardware_v3/coast/test_short_play.py'
    'hardware_v3/contact_fit/test_width.py'
    'hardware_v3/electronics/test_chassis.py'
    'strategy_v2/tests/test_mini_motion.py'
    'hardware_v3/field/test_field.py'
    'hardware_v3/field/test_d54.py'
    'hardware_v3/coast/test_validate_window.py'
    'strategy_v2/tests/test_mini_league.py'
    'hardware_v3/stop/test_stop.py'
    'hardware_v3/stop/test_witness.py'
    'strategy_v2/tests/test_mini_race.py'
    'strategy_v2/tests/test_mini_latency.py'
    'strategy_v2/tests/test_mini_delivery.py'
    'hardware_v3/stop/test_dispatch.py'
    'hardware_v3/coast/test_return_study.py'
    'hardware_v3/coast/test_goal_check.py'
    'strategy_v2/tests/test_mini_gmr.py'
    'hardware_v3/electronics/test_gmr.py'
    'hardware_v3/coast/test_gmr_return.py'
    'strategy_v2/tests/test_mini_signal.py'
    'strategy_v2/tests/test_mini_yield.py'
)
$vision = @(
    'rival_vision/test_closed_loop.py'
    'rival_vision/test_live_shadow.py'
    'rival_vision/test_shadow_eval.py'
    'rival_vision/test_gold_clock.py'
    'rival_vision/test_policy_use.py'
    'rival_vision/test_gold_recording.py'
    'rival_vision/test_heartbeat_timing.py'
    'rival_vision/test_reaction.py'
    'rival_vision/test_policy_trace.py'
    'rival_vision/test_paired_fix.py'
)
& $py -B -m pytest -q -p no:cacheprovider @drive
if ($LASTEXITCODE -ne 0) { throw '底盘或策略测试失败' }
& $py -B -m pytest -q -p no:cacheprovider @vision
if ($LASTEXITCODE -ne 0) { throw '视觉测试失败' }
```
