# Mini 294 · 第 102 秒守门复核和金球观察

[常规五分支](results/watch/review.html) · [金球 G7](results/g7/review.html) · [守门数据](results/watch/audit.json) · [动作影响](results/watch/effect/audit.json) · [CPU 对照](results/watch/alt/confirm.json) · [金球说明](results/g7/金球G7分支复验.md)

本包提供车端 CPU 只读联调、离线对抗回放与硬件工装。没有电机下发代码。默认常规 read，金球原 PPO。结果来自 294 mm 双车平面仿真，训练仍沿用 150 mm 半宽的旧策略先验。上轮模型、机械基线和端侧脚本保留在包内。随包规则来自原始项目的第一轮通知。比赛前复核正式规则和实物。

## 快速验收

从解压后有 models 和 strategy_v2 的目录运行。Python 环境与硬件采集环境分开。两个 HTML 在浏览器离线打开，无需服务。

```powershell
python -m pip install -r requirements.txt
python -m strategy_v2.watch_verify
python -m strategy_v2.end_verify
python -m hardware_v3.verify_stack
python -m rival_vision.verify
python -m hardware_v3.force.dryrun
```

第一项会用两色数据逐帧比较常规 read 与观察模式的速度、技能和意图，再切金球，检查观察器没有改变 PPO。读取 39 组验证样本检查预测和动作。硬件、相机、实物引起的误差需另标定，推理时延只计本机网络。

## 运行记录

```python
from strategy_v2.watch_live import WatchLivePolicy
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.g7_watch import install

bot = WatchLivePolicy("red", mode="observe", effect="models/effect")
loop = SensorLoop(bot)
gold = install(bot)
for i in range(746):
    t = .15 * i
    # 示例是静止模拟输入，实际用车上时钟和曝光时刻对应的场地坐标
    loop.pose(t, (390., 995.))
    loop.camera(t, {"frame":"field", "units":"mm", "pieces":[]})
    loop.radar(t, (2100., 1050.), (0., 0.))
    result = loop.tick(t+.04)
print(bot.reports)
loop.reset(golden=True)
gold.reset()
for i in range(46):
    t = .15 * i
    loop.pose(t, (1350., 1000.))
    loop.camera(t, {"frame":"field", "units":"mm", "pieces":[]},
                opponent_xy=(1730., 1100.))
    result = loop.tick(t+.04)
print(gold.last, gold.error)
```

- 常规 150 ms 一拍，每 300 ms 更新观察器。第 0 至 102 秒每隔 600 ms 取本车一次历史。要求从第 0 秒开始按时送入 171 帧。漏掉 150 ms 取样窗、预测错拍、重置、对手位姿失效或未凑齐历史，沿用原有保护和策略，不补发离门。车端的测量超时会触发既有停车逻辑。金球 3.90、4.50、5.10 秒使用局部窗口，不再安装 G5 或 G6。
- `observe` 只记录。`probe` 复验前版触发条件。`veto` 只允许模型支持的原触发。`swing` 加入新出击机会和直接清门备选。`replan` 在 swing 实际出击后，于 111 秒按最新历史再决定是否换招。四种改变动作的模式限实验复验，互斥，默认均关闭。后续程序仍检查回防、危险、堵塞和退出条件。
- `reports[0]` 中 `behind_tie_ahead` 按落后、打平、领先排列。`regulation` 的行按原策略、试探、直接清门排列，列为常规负、平、胜。`rival_direction` 的列按 1.2、3、6 秒排列。编码 0 静止、1 对手回防、2 对手进攻、3 向上、4 向下。`turn` 为试探、直接清门分别相对延续的变向概率。`alert` 只估算新增接触预警。
- 指定 `effect="models/effect"` 后，`effect["probe"]["retreat"]` 的 `if_read` 是继续原策略时预计回撤的概率，`if_action` 是试探时预计回撤的概率。只因改招分支发生的估计为 `action_only`，两边都会发生为 `both`，时间顺序仍是 1.2、3、6 秒。预测基于仿真位置事件，只做复盘，不奖励对手变向。
- G7 的技能分类针对仿真路由。触发判定和预测错误不能绕过原 PPO。见 [G7 模型核验](results/g7/intent_report.json)。独立 [NumPy 版](results/g7/g7_cpu.zip) 需解压到单独目录。

## 检查判断是否帮助比赛

[翻盘与保胜](results/watch/cost.json)里，protected 表示原来试探不能赢，改成沿用原策略后取胜。missed 表示放弃一次本可取胜的试探。by_true_lead 使用仿真分数作赛后审计，禁止当作实时输入。结合[独立局面的门线覆盖](results/watch/visibility.json)查看视野受限的位置。

## 实车对准和测量

先看[门线可见范围与时间戳](../hardware_v3/gate_sense/README.md)。对准自家门时，离底墙约 383.5 mm 的位置看不全前沿。发现疑似进出和模型矛盾就记录。未确认的进球不做加分，未见对面门内棋也不能认定对面是零分。复查动作尚未接管控制。

保持原 M294，候选 [L297 整角板说明](../hardware_v3/edge/README.md)和[误差敏感性](../hardware_v3/edge/errors.md)用于先打印[角柱试片](../hardware_v3/edge/stl/L297_sample.stl)。按[测量表](../hardware_v3/mechanical/measurement.csv)实测 Mini 底板孔、质量、轮廓和起步余量。复用[断电手推工装](../hardware_v3/contact/README.md)，禁止用电机冲击。高底盘收棋和封闭夹棋违反第一轮通知第 8 页的贴地操作要求。
