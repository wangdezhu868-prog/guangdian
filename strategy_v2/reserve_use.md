# Mini 麦轮 · 末段规划观察器

[三次选择复盘](results/reserve/review.html) · [金球首球曲线](results/g11/review.html) · [停表统计](results/reserve/制动差异.md) · [首印两件](../hardware_v3/coast/first.3mf) · [滑行台架与采购](../hardware_v3/coast/README.md) · [实测与拟合](../hardware_v3/coast_io/README.md) · [独立 CPU 包](../hardware_v3/coast_io/coast_cpu.zip) · [上版出击说明](relay_use.md)

先完整解压，在含 models 与 strategy_v2 的目录运行。推荐 64 位 Python 3.12。仅主策略回放需要以下依赖，硬件采集和参数拟合有独立说明。金球可另解压 [G11](results/g11/g11_cpu.zip) 并进入解压目录运行 `python check.py`。

```powershell
python -m pip install numpy onnxruntime
python -m strategy_v2.reserve_verify
python -I strategy_v2/reserve_check.py
```

## 只读示例

```python
from strategy_v2.reserve_live import ReservePolicy
from strategy_v2.flow_stream import SensorLoop

car = ReservePolicy("red", mode="observe")
loop = SensorLoop(car)
for i in range(800):
    t = i * 0.15
    loop.pose(t, (390., 995.))
    loop.camera(t, dict(units="mm", frame="field",
                        pieces=[dict(x=310., y=920., team="red", value=3)]))
    loop.radar(t, (2500.-(i % 50)*12., 1050.), (0., 0.))
    result = loop.tick(t + .04)
for report in car.reports:
    print(report["t"], report["recommended"], report["executed"])
loop.reset(golden=True)
```

示例的车体、棋子与雷达数据均为合成。真实回放使用同一局的秒时钟，区分测量和处理时刻。全场毫米坐标，白方由内部镜像。若某个传感器缺测，应跳过该次更新。不要重复使用旧帧伪造时间连续。先保存结果再 reset。

- **102 秒**。recommended 为 0 延续、1 试探、2 直清。采用此前训练的选择器。对手位置必须足够新鲜。
- **105 秒**。使用最近 3 秒 11 次观测和最多 32 枚棋的本机跟踪记录。九条计划按“当前动作 × 3 + 六秒后动作”编号。0 延续、1 改清门、2 改送棋。tentative 是暂定的下一步。adjusted 给出扣除预测分歧和增量风险后的估计效用差。score 依次是从当前至终局预计己方丢失、己方新增、对手丢失、对手新增的分值。
- **111 秒**。根据实际路径的新观测重新比较三种续招，planned 是之前暂定的动作。opponent 表示按当前动作和未来 1.2、3、6 秒分列的五方向概率，顺序为停、回防、进攻、上移、下移。paired 为清门或送棋相对延续的联合方向分布，行是延续、列是改招。change 只表示方向类别有别的估计概率，不是胜率。

observe 不采用额外干预。只读模式下后一个窗口的输入取自实际的基础控制轨迹，不能解读为上一次未执行建议的后果。selective 只采纳 102 秒建议。reserve 在三个窗口滚动选择。commit 按 105 秒暂定的方案执行最后一步，未获得 111 秒新追踪时放弃执行。clear_only、single、late、plain、raw 供消融回放。报告里的 executed 指软件选择，未向电机实际下发。金球保留 PPO。

## 把新的一局写成日志

先在解压目录运行两条命令，生成示例并核对报告。文件均用独占新建，重复运行要改用新的文件名。

```powershell
python -m strategy_v2.reserve_log --team white --sample --out white.jsonl
python -m strategy_v2.reserve_log --team white --input white.jsonl --out windows.json
```

每行是一次控制调用，tick 为控制秒数。pose、radar、camera 内的 time 为各自测量秒数。xy 用全场毫米坐标，radar.velocity 为可选的毫米每秒速度。camera 使用 field、mm 和完整 pieces 列表。缺测时整项省略，不重复提交同一个时间戳。新一局另建文件。尚未重放到的决策点也会出现在 missed。

[两侧掉帧检查](results/reserve/stream.json)分别在 103.50 至 104.10 秒不发某一路的 5 次新测量。触发超时后输出停车，恢复时清空本局历史。记录保留 102 秒建议，105、111 秒没有再触发。仿真只屏蔽当次不新鲜的战术，不保证和实车失联恢复相同。此工具不发送控制命令。

## 倒推对照

也可以把示例的策略替换为以下类，观察先学最后一步、再反推上一步的动作价值。三个候选值在 advantage 里，按延续、清门、送棋排列。record_only 为 True 时仍然沿用基础控制。要单独比较的备选方法为 max、greedy 和 only111。树模型给出的选择写入 recommended，原网络的建议写入 neural_recommendation。后者只作参考。

```python
from strategy_v2.reserve_back_live import BackwardPolicy
car = BackwardPolicy("red", method="exact", record_only=True)
```

强制选择仅用于接口验证。未接实车，模型推理时延不包括视觉采集、定位、通信和执行，急停、传感器失联和制动距离需独立验证。
