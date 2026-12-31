# Mini 麦轮车 · 出击与第二次选择

[常规赛多路复盘](results/relay/review.html)　·　[金球时序](results/g10/金球G10时序观察.md)　·　[三盘零件](../hardware_v3/near_touch_print/README.md)　·　[采集与回放](../hardware_v3/near_touch_io/README.md)　·　[旧版接口](pulse_use.md)

## 无设备验证

先完整解压，切到含 models 与 strategy_v2 的解压根目录运行。建议 Python 3.12 x64。金球可把 [G10 包](results/g10/g10_cpu.zip) 解压到另一空目录，进入目录运行 `python check.py`。硬件采集按独立说明安装额外依赖。训练权重和 GPU 仿真原始分支留在项目工作区。

```powershell
python -m pip install numpy onnxruntime
python -m strategy_v2.relay_verify
```

## 最小回放示例

```python
from strategy_v2.relay_live import RelayPolicy
from strategy_v2.flow_stream import SensorLoop

car = RelayPolicy("red", mode="observe")
loop = SensorLoop(car)
for i in range(800):
    t = i * 0.15
    loop.pose(t, (390., 995.))
    loop.camera(t, dict(units="mm", frame="field",
                        pieces=[dict(x=310., y=920., team="red", value=3)]))
    loop.radar(t, (2500.-(i % 50)*12., 1050.), (0., 0.))
    result = loop.tick(t + .04)
for report in car.reports:
    print(report["t"], report["suggested"], report["executed"])
loop.reset(golden=True)
```

这是合成输入。接入日志时，用测量时刻给数据打时间戳，tick 用调用时间，两者共用本局秒时钟。全场毫米坐标，白方自动镜像。没有测量就跳过对应数据源，严禁把旧帧当新测量。跨局要 reset，先保存本局报告。

- **observe** 沿用原控制逻辑，102 秒记录一次建议。0 保持原策略，1 试探，2 直清。未执行的动作没有真实反馈，故 updates 应为空。金球沿用原 PPO。
- **old、selective** 仅用于仿真与回放。前者按旧阈值决定是否试探，后者额外开放直清。只有进入新动作才在 102 至 105 秒每 0.30 秒写一条 updates。第一个点使用事前信息。最后一点的方向属于对当前状态的判断。baseline_direction 为保持原动作的估计，actual_direction 为所选动作下的估计，shift_probability 表示两种方向不同的概率。顺序为停、回防、进攻、上、下。没有反事实的实测真值。
- **relay、raw** 同样只用于回放。第 11 条记录才可触发第二次选择。next 为保守选择，optimistic 为不加风险折扣的选择。0 继续、1 改清门、2 改运送。forecasts 依次为以上三种动作在 1.2、3、6 秒后的五方向分布。gain 为常规胜平负效用差，胜 1 平 0.5 负 0。与最终算入金球的胜负口径有区别。只有位置仍新鲜才允许改变动作。

试验日志中出现的强制选择只用于检验接口，不能用于计算胜率。缺历史、丢时序、过期定位等会阻止新增动作接管。重放真实日志时，只有实际已经走过同一路径才解释后续预测。程序不会向驱动器发指令，不要把测试输出直接接到电机。
