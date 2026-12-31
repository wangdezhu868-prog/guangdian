# Mini 麦轮版 · 离线观察与实车准备

[新棋阵复盘](results/confirm294/review.html) · [独立检验](results/confirm294/复验报告.md) · [三次决策与停表滑行](Mini294三次决策与终停验证.md) · [金球审计](results/g11_audit/README.md) · [到货实测](../hardware_v3/mini_intake/README.md) · [首印两件](../hardware_v3/coast/first.3mf)

## 先看一局

用新版 Chrome 或 Edge 打开新棋阵复盘页，无需服务器。右侧为候选车，左右两边用绿色描边标记我方。选“对手指令改向”或“对手离开门区”。先看第 105 秒的判断，再看第 108 秒的反应。第 111 秒重新决策，第 114 秒看第二次反应。拖到停表和静止可查同一局的分数差。若要对比不同动作，点下面九个组合或换左、右侧下拉框。筛选统计按默认路线计算。

第 102 秒的试探可以被原控制器落实为侧翼动作或主动逼回防。之后的清门、送棋表示切换既有技能，延续会继续依据观测调整车速。门区统计以车心为准，进棋计分以整枚棋的位置为准，两个口径有意不同。

## 只读运行

把整个压缩包解到新目录，进入有 README.md 和 models 的目录。仅下面的校验与回放使用 64 位 Python 3.12、NumPy、ONNX Runtime。包中已包含推理模型。安装依赖需要可用的软件源或本地安装轮。复盘校验脚本只需 Python 标准库。

```powershell
python -I -B strategy_v2/confirm294_check.py
python -m pip install numpy onnxruntime
python -B -m strategy_v2.confirm294_cpu
python -B -m unittest hardware_v3.mini_intake.test_intake
```

接入 [SensorLoop 只读例子](reserve_use.md)时替换车对象，沿用原来的时间轴、定位、相机和雷达输入。

```python
from strategy_v2.confirm294_live import TurningObserver
from strategy_v2.flow_stream import SensorLoop

car = TurningObserver("red")
loop = SensorLoop(car)
# 收到连续数据并逐次调用 loop.tick 后再读取
for event in car.reports:
    print(event["t"], event.get("recommended"), event.get("executed"), event.get("turn_3s"))
```

- `recommended` 是当前本机历史下的建议，`executed` 是本模块实际执行的切换编号。观察模式只会执行编号 0，底层仍会运行原反馈。105、111 秒的建议以已经发生的路线为前提。**不能把观察日志中的三次建议直接串成一条已执行路径。** 运行代码没有接电机。
- `turn_3s` 给出相对于延续，改清门 clear、改送棋 deliver 后，三秒时对手请求方向不同的概率。gru 为网络，tree 为多输出树，calibrated 联合两者估计。这个字段不改变动作。首招没有该字段，位置不新鲜时为 None。无连续历史、超时或异常需看 SensorLoop 停车状态，不能把空预测当成 0。
- 实验复盘中右侧会走树模型选中的分支。只有仿真才能对同一状态真正分叉。车端时间测试从已准备好的局部状态开始，排除设备通信、视觉、融合与制动。不同主控需重测。
- 原工作区保留数据生成、训练和分析。离线包提供回放、模型、接口、审计结果、机械图与到货检查。GPU 复跑、金球审计重算及部分历史脚本还需要完整工作区里的训练记录和原始二进制轨迹。

## 到货之前

先用[孔配合试片](../hardware_v3/mechanical/light/stl/00_fit_coupon.stl)核准实物螺钉和工艺，按[滑行试验架](../hardware_v3/coast/README.md)复用手推板。首印两件需配合已有 D54、N04 与 A 半面。板件、传感器及电源见[硬件入口](../hardware_v3/mini_intake/README.md)。车体保持四面开放平推，四个承力孔到货后再核准。台架件不随车参赛。
