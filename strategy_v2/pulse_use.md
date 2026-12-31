# Mini 推棋车的守门决策回放包

[双路复盘](results/pulse/review.html)　·　[金球触板复盘](results/g9/review.html)　·　[半面试架](../hardware_v3/tactile/README.md)　·　[触板电路](../hardware_v3/touch_io/README.md)　·　[原定位与回放说明](lanes_use.md)

## 先跑无设备回放

在压缩包的解压根目录运行。不要从压缩软件里单独打开脚本。推荐 64 位 Python 3.12，安装依赖后可离线运行。

```powershell
python -m pip install numpy onnxruntime
python -m strategy_v2.pulse_verify
python -m strategy_v2.lanes_verify
```

解压 `strategy_v2/results/g9/g9_cpu.zip` 到另一空目录，再进入其中运行 `python check.py`。金球验证使用触板代理样例。板上标定、对时、丢帧处理和急停必须分别验证。常规策略和金球实验都不会刷写固件或驱动电机。

## 用采集数据联调

```python
from strategy_v2.pulse_live import PulsePolicy
from strategy_v2.flow_stream import SensorLoop

car = PulsePolicy("red", strategy="observe")
loop = SensorLoop(car)
for i in range(800):
    t = i * 0.15
    loop.pose(t, (390., 995.))
    loop.camera(t, dict(units="mm", frame="field",
                        pieces=[dict(x=310., y=920., team="red", value=3)]))
    loop.radar(t, (2500.-(i % 50)*12., 1050.), (0., 0.))
    result = loop.tick(t + .04)
for report in car.reports:
    print(report["t"], report["proposals"], report["behind_tie_ahead"])
loop.reset(golden=True)
```

上面是合成数据。用真车日志时，把原始测量时间和实际调用时间分开，使用同一局的秒时钟。坐标按毫米，双方位置都用场地全局坐标，白方由内部做镜像。雷达只有位置可信时可以省略可选的速度字段。测不到不能拿上一帧冒充新观测。阵营只用 red 或 white。每次换局都重新 reset。失去时序连续性后，控制器不会用零填充的短片段强行判断。

### 两个窗口的含义

- 第 78 秒取前 131 行，给出当前落后、打平、领先的概率，以及若延续到 102 秒再处理的预期。此时 `delta_at_102` 仍是晚出击的两项净胜分预测。`early` 由另一组树模型单独回答现在是否值得试探。
- 第 102 秒取前 171 行，包含过去 24 秒真实选择带来的局面。方向概率 `direction[策略][时距][方向]` 的三个策略依次为原计划、试探、直接清门。时距依次为 1.2、3、6 秒。方向依次为停、回防、进攻、向上、向下。该时刻的网络输出按训练范围解释，尤其在早出击之后应谨慎。
- `route[替代动作][时距][回防或离门][组合]` 的最后一维是两路都没有、仅改招发生、仅延续发生、两路都有。替代动作先试探后直清。相同动作时刻只能执行一种，车上无法看到另一种的真实未来。
- `wait_value` 和 `delta_at_102` 使用常规胜 1、平 0.5、负 0。它们既不等于棋子分差，也未计金球。实际榜单单独使用配套的金球结果。`spread` 是三成员预测差值的标准差，不代表经验证的概率区间。
- `proposals` 中 0 继续当前反馈计划，1 按对手位置选择侧翼、逼回或直清，2 直接清门。78 秒的建议必须等下一窗口用新观测重算。早走后可能已不在守门状态，届时延续现有动作。

### 实际出招后复查

将示例中的导入改为 `from strategy_v2.pulse_update import UpdatePolicy`，初始化改为 `car = UpdatePolicy("red", strategy="pulse")`。只在 78 秒未提前走、102 秒确实采用了新动作、103.2 秒有新鲜位置时才产生 `car.updated`。其中 `target_s` 指向第 105 秒，方向顺序同上。更新只读取这一条已经执行的路径。它不改变电机指令。不要在 observe 回放中把没有实际走过的试探套入更新器。红白验证会特意强制一次不同动作，只为了检查两个方向的接口。

### 联调模式

默认 `observe` 记录建议并沿用 read，金球用原 PPO。试验值仅用于仿真或记录回放。`old` 只按旧阈值在 102 秒触发。`pulse` 只在 102 秒按联合网络和树模型选择。`advance` 允许 78 秒预判式试探。`credit` 用标准物理组直接学习提前试探的净收益，再走同一个 102 秒决策。`reaction` 在接近时利用回防、离门预测区分两招。其余消融可查 [选择函数](pulse_rule.py)。

若存储损坏，启动时会拒绝加载相应模型。运行中若局部历史缺失、时机已过或跟踪过期，新增出击逻辑不接管。前置停车检查优先，速度采样器只在主动出击后改变非零请求。碰撞代理无法验证实车安全，勿与驱动器直接相连。
