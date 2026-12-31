# 白方 12 次提议冲刺，为什么还在执行普通回推

**技能选择和提前结束当前路线由两个输出控制。** 在[放宽推棋段占位的白方记录](results/consumption/commit_white.json)中，10 号冲刺的 12 次提议都可行。7 次由网络实际前向选中，另 5 次沿用上次选择。7 次前向的切换 logit 全部小于零，沿用拍也不请求切换。此时 0 号路线仍在第 0 个进场航点，推棋从第 3 个航点开始。旧路线既未完成、到期，也未触发停滞判定，所以执行器 12 次都保留 0 号。

两色均用同一组合成双摄图、固定车位与 CPU ONNX。每色 16 次策略调用，9 次网络前向。两次提交都是在没有活跃路线时启动 0 号。没有发出底盘帧。下表按局内时间列出[白方逐拍复核](results/consumption/commit_white_audit.json)中的 7 次冲刺前向。[红方记录](results/consumption/commit_red.json)及[复核](results/consumption/commit_red_audit.json)中没有冲刺提议。[原版候选搜索](plan_evidence.md)的白方 12 拍提议的是 9 号，本页使用[允许额外推棋候选的试验组](../strategy_v2/mini_push.md)。

| 局时 s | 最近双摄曝光 s | 对手定位年龄 ms | 切换 logit | sigmoid 输出 | 本拍视觉证据 |
|---:|---:|---:|---:|---:|---|
| 0.45 | 0.35 | 100 | −2.731575 | 0.061136 | 新图确认 |
| 0.75 | 0.65 | 100 | −2.423107 | 0.081428 | 新图确认 |
| 1.05 | 0.80 | 250 | −2.297432 | 0.091336 | 没有新图 |
| 1.35 | 0.80 | 550 | −2.077978 | 0.111256 | 没有新图 |
| 1.95 | 1.85 | 100 | −2.758468 | 0.059610 | 新图确认 |
| 2.25 | 2.15 | 100 | −2.439535 | 0.080207 | 新图确认 |
| 2.55 | 2.45 | 250 | −2.299322 | 0.091179 | 有新图，未重新确认对手 |

表中四舍五入到 6 位小数。完整值保留在 `commit_heads[].head.switch_logit`。切换概率按 `1 / (1 + exp(−logit))` 换算。当前确定性策略严格要求 logit 大于 0，即概率超过 0.5。恰好等于 0 也不切换。5.96% 至 11.13% 是终止当前路线的 Bernoulli 参数，不能当作选中技能 10 的概率、进球率或胜率。

## 连续前向是否看见了两次

两次恢复段分别连续选中 10 号 4 次和 3 次，产生 5 对相邻前向，4 对的最新曝光时刻不同。重复决策拍不增加连续次数。若每段只计首次连续两次选中，时刻为 0.75 和 2.25 秒。也只有这两对的两端都在本拍消费了新图并确认对手。各拍共享 GRU 记忆，无法视作独立比赛样本。

- 0.90 秒首次消费局时 0.80 秒的曝光。这一拍沿用技能，没有前向。1.05 秒再次前向时虽然本拍无新图，最近曝光相较 0.75 秒的前向已改变。
- 1.05 和 1.35 秒两次前向依赖同一组曝光。到 1.35 秒定位已有 550 ms，超过新观测首次消费的 300 ms 限制和跟踪器 450 ms 的重获间隔。此时策略继续使用此前已消费的记忆，未把旧图作为新定位。相机 600 ms 超时、局部执行器 1.5 秒和网络 1.8 秒记忆有效期各自独立。仅靠连续两次前向，可能把一条过旧位置重复计作两次视觉确认。
- 1.50 秒出现 `camera_timeout`，没有进入策略。1.65 秒恢复时 `epoch` 从 3 变为 4，连续次数和此前曝光记录都清空。两段 0 号路线的期限分别约为 9.359 和 10.859 秒。
- 2.55 秒有新图，但定位来自先前的曝光。判断是否连续确认对手，要看两次前向各自的 `visual_evidence`，不能只看 `pair_distinct_exposures`。

## 检查方式

[记录器](commit_trace.py)只临时包装当前车的金球策略实例、选项头及同步 ONNX 会话。每次保留真实输出的技能 logits、执行时掩码和终止 logit。无前向的拍不补值。正常结束或抛出异常后恢复原实例方法。默认部署不启用。复核会检查筛选后的 argmax、切换信号、决策时刻、前后路线状态、候选可行性及实际提交。无法逐拍配对时拒绝输出。旧版 `--trace-plan` 仅支持原始技能库，缺失的 logit 保留为空。

从工程根目录在独立进程运行。前两行只复核归档，无需 ONNX、Warp 或硬件。第三行启动同样的合成图像推理，输出路径须空闲。去掉 `--push` 可记录原版。按相同方式把 `white` 换为 `red` 可重放另一侧。

```powershell
python -B -m pytest -q -p no:cacheprovider rival_vision/test_commit_trace.py -k "not inference"
python -B -m rival_vision.commit_trace --record rival_vision/results/consumption/commit_white.json --out tmp/commit_white_check.json
python -B -m rival_vision.commit_trace --demo white --push --out tmp/commit_white.json
python -B -m rival_vision.commit_trace --record tmp/commit_white.json --out tmp/commit_white_audit.json
python -B -m pytest -q -p no:cacheprovider rival_vision/test_commit_trace.py -k inference
```

实拍回放沿用[原有参数](closed_loop.md)，在进入单局回放前安装记录器。要求金球局和只记录的 `WholePolicy`。若需指定候选库，须在包装前明确选择。在线观察也可在首拍之前用 `record(shadow.car, run_observer)` 包装整个观察过程，并让 `run_observer` 返回启用了 `trace_plan=True` 的完整单局记录。

```python
from rival_vision import closed_loop, commit_trace

report = commit_trace.record(car, lambda: closed_loop.replay(
    folder, motion, lenses, planes, centers, car, lag_ms,
    timed_gold=True, trace_plan=True))
summary = commit_trace.audit(report)
```

## CPU 与 Warp

[车端 CPU](../strategy_v2/portable_runtime.py)按本恢复段内成功的策略调用推进，交替执行网络前向与沿用。[Warp 比赛](../strategy_v2/match_runner.py)按仿真步推进，默认[确定性策略](../strategy_v2/policy_net.py)同样采用带掩码的最大值和严格大于零的切换门槛。下一拍两者都保留提议技能并清零主动切换位。[PPO 训练](../strategy_v2/ppo_hrl.py)可采样终止动作。

[CPU 执行器](../strategy_v2/portable/skills.py)与 [Warp 执行器](../strategy_v2/skills.py)都要求提议可行，且空闲、路线完成、达到期限、停滞或明确切换至少满足一项。停滞要求距离上次检查超过 1.35 秒且位移小于 35 mm。Warp 用 5 ms 物理步时钟，临界值可能受单精度影响。另有[实验性重选](../strategy_v2/mini_plan_kernel.py)可在模式 1 和 6 下重提已在运行的 10 号，本页推段试验对应模式 2。当前样本只能解释固定观测下的执行结果，无法证明更早切换会提高胜率。
