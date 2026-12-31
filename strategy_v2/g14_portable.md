# G14 金球赛果与对手方向观察器

[推理源码](g14_portable.py) · [单元测试](tests/test_g14_portable.py) · [冻结设计](g14_design.py) · [训练窗口](g14_data.py)

只输出诊断概率。不会改动原 PPO、下发指令或代替安全控制。赛果预测基于已采集策略的延续，无法直接推断换线会不会赢。

## 单车逐拍接入

在项目根目录启动 Python，使用 NumPy 和 ONNX Runtime 的 CPU 提供器。每台车分别创建实例。将 [risk.onnx](results/g14/risk.onnx) 与同次训练的 [train.json](results/g14/train.json) 置于同一目录。构造时按 train.json 顶层 onnx 字段校验文件的 SHA-256，再从已校验的字节加载模型。需从可信来源一起取得这两个文件。

~~~python
from strategy_v2.g14_portable import Forecast, decode

observer = Forecast("strategy_v2/results/g14")
observer.reset()
previous_cmd = None

# packet 是本车按时间顺序取得的发令前观测。以下接口由车端提供。
for packet in packets:
    y = observer.step(
        packet.tick, packet.local, packet.tracks, packet.side,
        cmd=previous_cmd, active=packet.active,
    )
    if not packet.active:
        break
    if y is not None:
        information = decode(y)
        opponent_risk = information["outcome"]["opponent_win"]
        next_axes = information["direction_600ms"]
    # 沿用已有控制器。下一拍传入本拍实际发送的自车命令。
    previous_cmd = existing_controller(packet).copy()
~~~

- t 为金球开局后的整数拍，周期 0.15 秒。第 12 拍即 1.80 秒开始提供观测，首帧允许 cmd=None。第 20 至 28 拍即 3.00 至 4.20 秒有完整连续历史时返回单个 float32[15]，其余时刻返回 None。
- local 使用 [g7_options.local](g7_options.py) 当前一行 28 维特征，需要此前 4 拍的自车姿态。因此构造首帧前至少从第 8 拍开始保留里程。视野内没有对手时沿用该特征函数的不可见标记。
- tracks 是我车当前 32 条相机轨迹，取前 6 列的场地 x、y 毫米坐标、队色、棋值估计、年龄秒、置信度。空轨迹的年龄为负。side 为整数，红 0 白 1。沿用项目的场地坐标和颜色约定，切勿预先镜像。
- cmd 是上一拍本车向执行器下发的场地速度 [vx,vy]，单位 m/s。禁止传入本拍拟发命令或对手命令。每个编码帧使用本拍与上一拍的视觉观测，另加上一拍命令。第 20 拍对应观测 12 至 20、命令 12 至 19。第 28 拍对应观测 20 至 28、命令 20 至 27。
- 漏拍、乱序、重复拍、换色或缺命令时清空历史，以当前有效观测重新开始。active=False 或超过预测窗口时清空并停止预测。输入异常会清空历史后抛出异常。新对局开始前显式 reset()。缺帧期间不填零、不沿用上一拍概率。

## 批量推理与输出

~~~python
# x.shape == (N, 8, 53)，未归一化的 float32 编码，N >= 1
p = observer.raw(x)
assert p.shape == (len(x), 15)
first = decode(p[0])
~~~

raw 不改变逐拍历史。输入由 [vision](g8_inputs.py) 和 [encode](g10_inputs.py) 构造，时间从早到晚排列。模型内部做归一化。输出由三组独立的概率向量组成，每组加总为 1，无需再取 softmax。

| 数组切片 | decode 键 | 顺序 |
| --- | --- | --- |
| 0:3 | outcome | 我方单独胜、对方单独胜、未决（同时得分或超时） |
| 3:9 | direction_600ms | 对手 4 拍后的指令方向 |
| 9:15 | direction_1200ms | 对手 8 拍后的指令方向 |

两组方向均按 [DIRECTION](g10_inputs.py) 顺序输出 stop、our_end、their_end、minus_y、plus_y、ended。含义分别是停、朝我方得分端、朝对方得分端、场地 y 减小、场地 y 增大、届时已结束。方向标签来自指令速度的主轴，速度低于 0.1 m/s 计为停。它描述指令走势，无法证明对手的主观意图。ended 属于独立类别。

## 离线包与验收

保留 strategy_v2 包结构及 [g14_portable.py](g14_portable.py)、[g10_inputs.py](g10_inputs.py)、[g8_inputs.py](g8_inputs.py)、[g7_options.py](g7_options.py)、[g5_option.py](g5_option.py)，模型目录可以单独指定。无需 PyTorch、Warp 或仿真器。部署时应让诊断故障与电机控制隔离，缺失预测时继续原策略。

~~~powershell
.\.venv-strategy-gpu\Scripts\python.exe -B -m pytest -q -p no:cacheprovider strategy_v2/tests/test_g14_portable.py
~~~

测试使用录入窗口的假网络，并在安装 onnx 时额外生成一个动态批量小图，使用 CPUExecutionProvider 真正执行。另在 G12 的 main_A 和 random_B 取每隔 16 对的红白样本，逐拍比较得到 540 个有效窗口，与 [训练输入函数](g14_data.py) 逐元素完全一致。这些测试核对接口、时序与数据，不评价真实模型精度或胜率。
