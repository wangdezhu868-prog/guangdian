# 横穿后能否继续前进？先用前摄确定对手还在不在画面里

版本 `mini-edge-0.17.0` · [Mini 主入口](../strategy_v2/mini_execution.md) · [上一轮近距定位和恢复原航段](quality.md) · [逐场组合结果](results/edge/joint.json) · [GPU 执行压力测试](results/edge/stress.json)

**结论**　维持现有主策略和固件。新增的前摄小网络能在对手只露出一部分时继续跟踪图像方向，适合先做实车旁路记录。仅凭轮廓向外移动就提前恢复原航段，仍可能赶不上对手折返。下面的停车和短退只在仿真里运行。

## 先看新场景的得失

把 12 个新开局各跑两次。对手先横穿，之后继续离开或朝我车一侧折返。两种走法在 500 ms 曝光及之前共享画面。初始纵向间隔 415、445、510 mm，每档四个种子。以下只汇总这 12 对，另外 3 对旧样例、1 对弱抓地和 2 个空场分开留在原始表中。

| 决策 | 折返全程留足间距 | 折返接触 | 因相机深度提前终止 | 正常横穿全程留足间距 | 正常横穿相对原策略的平均进度 |
|---|---:|---:|---:|---:|---:|
| watch 原实验对照 | 2/12 | 5 | 3 | 12/12 | 基准 |
| 组合停车 | 4/12 | 4 | 0 | 12/12 | −48.5 mm |
| 组合停车加有条件短退 | 5/12 | 3 | 0 | 12/12 | −60.9 mm |

全程通过要求完整跑到 1,950 ms，按 5 ms 运动段连续检查，两车中心的最大轴向间距始终大于 328 mm。两车都是 294 mm 锁航方形，328 mm 包含 34 mm 余量。进入保护区但未接触也记失败。进度按距首个航点的距离减少量计算，只对两边全程通过的同一开局做差。原策略有三例在相机深度超限时提前终止，改动后这三例都走到了接触。不能直接把接触数之差当成避免碰撞的数量。

- **没有首次定位时**，8 个新折返直到结束都没有给策略提供有效坐标。若 300 或 450 ms 时连续两次主曝光都有可见框，且最近一帧趋势向外，先请求停车，等新定位或由原有 600 ms 无定位保护接管。新增通过的两例是 8240008、8240011，起距都是 510 mm。[单独停车对照](results/edge/stop/summary.json)里，这 8 例与固定 300 ms 刹停的触发相同。两个空场都没有触发图像停车，纯定时方案在两个空场都停车。样本还不足以证明对复杂背景也能节省时间。
- **已有定位时**，仅当当前技能为 8、目标仍是 (750, 1000) mm、前摄新定位在车前 523 mm 内、横向差小于 328 mm，且图像运动与目标所在侧一致并向外时，试验停车或退让。原有制动优先，单次窗口最多 450 ms。[只在确认后动作](results/edge/score.json)仅触发 3/12 个新折返，停车通过 2/12，短退通过 3/12。
- **短退额外需要车后已确认畅通**。仿真明确假定测试走廊预先查过，还逐拍检查后摄、棋子、边界和图像趋势。最多连续三个 150 ms 的 −0.298 m/s 请求，随后清零。没有后方通行证据时禁止短退。真实旁路没有该授权。额外获益来自 8240006，原始短退的最小余量仅 0.554 mm。
- [组合复算代码](edge_joint.py)在 300 ms 用已到达的观测决定应核对的完整轨迹。逐拍检查指令、保护状态和实际运动，任一处偏离都要求重新采集。共 102 条基础闭环、18 条提前停车分支和 14 条换向分支。相同前缀、相同动作的记录复用，未把分支相加当成独立对局。

上述对照采用上一轮 near 近距网络、原卡尔曼跟踪、金球策略和 watch 保护。对手按给定轨迹运动，折返时加速度方向从横向向我车偏 5°。每 150 ms 决策一次，主曝光在窗口第 50 ms，原结果在第 135 ms，旁路在第 142 ms 可用。旁路每次按增加 7 ms 排队，主链路沿用原时序。这个预算未用树莓派双摄测量。全表均为合成短片段，不代表整场胜率。

## 为什么定位丢了还要单独看轮廓

[标注](edge_data.py)使用原渲染器，在模糊前截取可见像素，扣去被棋子遮挡的部分。可见面积至少 256 像素且宽高各至少 8 像素才做正样本。原网络训练时会拒绝部分出画或底面中心无法可靠反投影的目标。新网络仅回归可见区域，不输出车的场地坐标，也不修改原跟踪器。

[训练](edge_train.py)复用项目的 [ResNet18 前两段](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)与 [CenterNet](https://github.com/xingyizhou/CenterNet) 中心点和偏移回归设计，从上一轮 near 权重开始。4,800 张训练、640 张验证、800 张留出，随机种子分开。RTX 4060 Laptop GPU 上训练 8 轮，用时 40.49 秒，选择验证损失最低的第 8 轮。在验证集精度至少 90%、无车和全出画均无误报的条件下，优先选择截边框匹配数最多的阈值 0.20。新网络 775,959 参数，验证集 CUDA FP32 与 CPU ONNX 输出最大绝对差 7.63×10⁻⁶。[训练记录](results/edge/model/fit.json)

| [留出画面](results/edge/frames.json) | 原近距网络，320 × 192 | 可见框网络，160 × 96 |
|---|---:|---:|
| 截边等原定位拒收类，可见框 IoU ≥ 0.50 | 41/432 | 428/432 |
| 原定位接受类，可见框 IoU ≥ 0.50 | 164/243 | 243/243 |
| 无车及全出画时仍报框 | 0/120 | 0/120 |
| 仅剩极小碎片时仍报框 | 0/5 | 1/5 |
| 本机单线程 CPU ONNX 单次 p50 / p95 | 18.506 / 19.301 ms | 4.853 / 5.263 ms |

两路任务不同，表中只对比可见框匹配。新网络是额外开销。对每张图保持镜头、随机数和背景等条件，单独擦去车体后仍有 9/800 张报框。432 个截边样本中，有 423 个同时满足原图匹配和擦除后静默。同一渲染器产生的纹理、轮廓和遮挡规律可能使数字偏高，真实双摄尚未采样。

[图像运动](edge_signal.py)在 320 × 192 坐标系中取最近 200 ms 的可见框中心，用 [Theil–Sen 斜率](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.theilslopes.html)取各点对斜率的中位数。至少 3 个样本且跨越 100 ms，断开超过 100 ms 就重置。中心左右各留 16 像素，向外或向内速度达到 80 像素/秒才表态。另做了[由主检测框启动的稀疏光流](edge_flow.py)，参考 [OpenCV 的双向 LK 检查](https://github.com/opencv/opencv/blob/4.x/samples/python/lk_track.py)。两者都包含自车运动和画面裁切的影响。

[旧轨迹回放](results/edge/play.json)按每个决策点能收到的最新结果统计。在原横向折返的 12 例中，图像框趋势 12 例观察到向内，光流 4 例。正常横穿 12 例没有报向内。改成向我车偏 5° 后，8130000 只有第 300 ms 用到一次定位，等到第 1,500 ms 首次看出向内，第 1,515 ms 就进入保护区。只剩 15 ms，连一拍决策都等不到。**历史坐标不能证明车道仍被堵住，图像向外也不能证明车道已经清空。**

## 换向快了，为什么有时还会更差

只取触发短退的 7 对开局，在仿真中将平动轴变号后的首个 10 ms 样本归零，重新执行视觉、策略和麦轮运动。观测首次负向请求到沿 X 反向速度超过 5 mm/s 的间隔。标称 12 条从 195 ms 缩至 85 ms，弱抓地 2 条缩至 100 ms。[逐拍重跑](results/edge/flip/summary.json)

| 同为 415 mm 起距、向内折返 | 短退拍数 | 900 ms 内最远退距 | 标称最小余量 | 扰动下进入保护区 |
|---|---:|---:|---:|---:|
| 8130000 | 3 → 3 | 43.7 → 97.0 mm | +0.554 → +51.357 mm | 754 → 0 / 1,600 |
| 8240006 | 3 → 2 | 43.7 → 48.0 mm | +0.554 → +4.780 mm | 754 → 908 / 1,600 |

箭头从原执行器到换向清零。第二例清零后，600 ms 时图像不再支持继续短退，后续请求随之改变。这两条轨迹同时反映了执行器响应与闭环改变动作的影响。

[CUDA 重放](edge_stress.py)固定每条已生成的请求序列，组合 56 条序列 × 400 套时序 × 4 种抓地假设，合计 89,600 次。23 次 CPU 对照的位置差小于 0.00006 mm。8240006 的 908 次由延迟 320、周期 320、丢帧 220、抖动 48 组成，另有 60 次采样点达到车体重叠条件，包含在 908 次内。四种抓地各有 227 次越界。这些是设计的扰动组合，不能估计实车概率。压力测试未按变化后的运动重新生成相机画面，原本提前终止的序列也没有补足时长。

下一轮优先检验**停车后何时恢复原航段**。先固定上述两条相反案例，把延迟与主曝光相位引入逐拍重渲染。同步考察正常横穿损失、首次越界和前进恢复时间，再用新开局复核。实车应记录四向换向时刻、编码器和地面实位移，分开估计轮速响应与打滑。暂不改固件，不启用主动短退。

## 真实双摄只观测接入

沿用[双摄采集接口](front_shadow.md)。默认 `FrontShadow` 和 paired_cut 不变。仅在采集程序显式选用 [EdgeShadow](edge_shadow.py) 时记录可见框。下面假设已确认双路 20 Hz 和主对 50 ms 偏移，相位不稳时沿用原接口的手动分流。

```python
from rival_vision.edge_shadow import EdgeShadow

live = EdgeShadow(lenses, planes, centers, models_root,
                  team="red", golden=True, timed_gold=True, pair_offset_ms=50)
```

原来的 `begin`、`pose`、`image`、`process`、`poll` 继续使用。采集期间另设一个消费者循环调用 `live.side_step()`，返回 False 时等待下一帧。主工作线程不会代为运行旁路。只保留最新一张已接纳的前帧，推理前后都拒绝超过时限的结果，旁路不写回跟踪器。结束采集时先停止并等待各工作线程，再取 `live.finish()["edge_shadow"]`。核对 `counts` 的 replaced、expired、undrained，以及 `events` 的 sensor_ns、begin_ns、done_ns、proposal、edge 和 lk。对照不开旁路的主对延迟、断流次数和有效定位数。

[回调复测](edge_bridge.py)使用 near 模型与合成时钟，顺序消费，覆盖 18 条轨迹、211 次主对、386 张额外前帧、229 次决策。实际重跑 ONNX 与策略后，原主链路和旁路观测均与归档匹配，发送 0 帧。[结果](results/edge/bridge.json)不涵盖真实双摄错相、线程抢占或掉帧。

## 本机复核

从项目根目录逐行运行。下列本机入口 `tmp/mini_local.py` 统一限单逻辑 CPU、互斥和内存，未纳入 Git。其他环境落实同等资源限制后可直接用 `python -B -m rival_vision.edge_joint` 复核组合表。先核对旧版[视觉资产和回放依赖](quality.md)。归档核对会重建运动，使用已保存的检测，带 `--onnx` 的检查另需本机模型。

```powershell
$py = '.\.venv-strategy-gpu\Scripts\python.exe'
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_joint
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_score --onnx
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_stop
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_flip
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_bridge
& $py -B -u tmp/mini_local.py cuda_preflight rival_vision.edge_stress
& $py -B -u tmp/mini_local.py cpu pytest -q -p no:cacheprovider rival_vision/test_edge.py rival_vision/test_edge_flow.py
```

模型保存在本机 `E:\guangdian\rival_vision\results\edge\model\edge.onnx`，校验值见 [fit.json](results/edge/model/fit.json)。训练起点为 `rival_vision/results/quality/model/best.pt`。权重、模型和训练缓存均留在本机。训练与压力测试用 CUDA，双摄网络按 CPU ONNX 接口运行。

需要完整重建时，在输出尚不存在且已备齐上一版资产的隔离工作区，依次运行以下模块。已有归档请直接用上方的复核命令。重训可能因驱动和数值差异改变动作，数字以本次记录为准。

```powershell
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_data
& $py -B -u tmp/mini_local.py cuda_preflight rival_vision.edge_train
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_eval
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_play
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_loop
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_score --onnx --save
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_stop --generate
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_joint --save
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_flip --generate
& $py -B -u tmp/mini_local.py cuda_preflight rival_vision.edge_stress --save
& $py -B -u tmp/mini_local.py cpu rival_vision.edge_bridge --save
```
