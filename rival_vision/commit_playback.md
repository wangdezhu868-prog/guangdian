# 连续两次冲刺提议后，切换技能会改变速度吗

**白方两次切换都成功，8 拍的实际技能改变了，速度请求和底盘预览帧没有变化。** 在局时 0.75 秒，原 0 号回推路线的下一点为 (1500, 1345) mm，10 号冲刺的新目标约为 (1500, 1354.9) mm。两条路线都从固定车位 (1500, 1000) mm 沿场地正 Y 方向前进，请求均为 (0, 0.65) m/s。车位固定，未实际走到路线分叉处。2.25 秒在恢复后的第二段再次成功切换。

| 同一阵营内与原 push 对照 | 主动切换局时 s | 活跃技能不同 | 速度请求不同 | 预览帧不同 |
|---|---|---:|---:|---:|
| 白方 twice | 0.75、2.25 | 8/16 | 0/16 | 0/16 |
| 白方 two_fixes | 0.75、2.25 | 8/16 | 0/16 | 0/16 |
| 红方 twice | 无 | 0/16 | 0/16 | 0/16 |
| 红方 two_fixes | 无 | 0/16 | 0/16 | 0/16 |

[白方三组原始记录](results/consumption/twice_white.json)和[逐拍复核](results/consumption/twice_white_audit.json)，[红方三组原始记录](results/consumption/twice_red.json)和[逐拍复核](results/consumption/twice_red_audit.json)。每组分母为同一段合成输入下 16 次有效策略调用，控制器只记录，实际发帧数均为零。两次触发都已有两次不同的对手曝光，不能据此判断两种触发条件谁更好。

## 三组如何比较

- 三组都使用 [PushSkillLibraryCPU](../strategy_v2/mini_push.py)、相同的双摄图片、位姿、曝光时钟和金球 PPO。对照组 `push` 保留原有切换输出，不注册动作过滤器。
- `twice` 对齐 [mini_commit_kernel 的模式 3](../strategy_v2/mini_commit_kernel.py)。旧技能仍活跃且不是 10 号，网络前向提议可行的 10 号而原切换位为零，才累计一次。要求同一旧技能、同一提交时刻连续两次满足条件，且旧路线尚未进入推棋阶段。只把切换位改为真。真实前向以成功返回的 ONNX 选项头为准，中间沿用拍不计数。时钟到期、路线结束、停滞和策略恢复都会清掉旧记录。原切换请求仍由原执行器处理。
- `two_fixes` 还要求相邻两次满足条件的前向各自消费同拍对手新定位，且第二次曝光更晚。用 [GoldClock](gold_clock.py) 当前接收的曝光核对 `policy_use.fix`。两次前向之间的沿用拍即使收到新图，也不能替代所需的新定位。参见[仅靠前向可能重复使用一张图](commit_trace.md)。

[回放程序](commit_playback.py)在独立实例上临时安装 `car.sprint.action_filter`，正常结束和异常退出均恢复。只在离线录制中启用。复核使用原始 logits、掩码、实际策略调用和提交前后的路线重算每拍，按同一决策时刻核对三组己车位置、对手估计、棋子记忆和候选，核对首次干预及之前的网络输出一致。之后允许网络随各自的路线状态变化。速度请求比较场地坐标系数值，预览比较门控后的完整帧字节。

## 复现

在工程根目录每行运行独立进程。前两行只读归档，无需加载 ONNX 或 Warp。第三行使用本机 CPU ONNX、已有[带棋演示](paired_fix.md)和固定 75 ms 图像处理延迟。输出路径须空闲，换为红方时把 `white` 改为 `red`。

```powershell
python -B -m pytest -q -p no:cacheprovider rival_vision/test_commit_playback.py -k "not inference"
python -B -m rival_vision.commit_playback --archive rival_vision/results/consumption/twice_white.json --out tmp/twice_check.json
python -B -m rival_vision.commit_playback --demo white --out tmp/twice_white.json
python -B -m rival_vision.commit_playback --archive tmp/twice_white.json --out tmp/twice_white_check.json
python -B -m pytest -q -p no:cacheprovider rival_vision/test_commit_playback.py -k inference
```

实拍金球录像沿用[无动力回放](closed_loop.md)的 `--recording`、`--motion`、`--lenses`、`--planes`、`--centers`、`--latency-ms` 和 `--out`。三组必须采用相同的固定时钟。回放无法测量换路后新的车位与视觉反馈，也无法推出碰撞结果或胜率。
