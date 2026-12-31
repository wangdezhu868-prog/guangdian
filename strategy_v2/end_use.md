# Mini 麦轮版 · 终局和接触实验包

[九分支复盘](results/endplan/review.html)　·　[九组合留出统计](results/endplan/audit.json)　·　[闭环比赛](results/endplan/closed.json)　·　[守门专项](results/endplan/release.json)　·　[金球复验](results/g6/trial/audit.json)　·　[手推测力台架](../hardware_v3/contact/README.md)

## 这版应该怎样用

保留 read 和金球 PPO。优先用 `ReleaseLivePolicy` 的观察模式，记录第 102 秒守门时怀疑落后的局面。在 2,540 个四路有效的全量仿真配对里，仅 125 组符合条件。试探胜 52 局，直接清门胜 37 局，原策略两次分别胜 33 和 32 局。实际领先却误判的 25 组里，试探只赢了 16 局。触发组风险预警由 19 升到 25。不要用这个小组的增幅估算整场胜率。

先从录像核对是否真的落后，再核对对手是否回撤、换边后棋子是否跟着移动。[金球胜率敏感性](results/endplan/break_even.json)和[校准数据](results/endplan/confidence.json)只用于复盘。九宫格中取消“校准估胜率”即可查看原始数值。当前 GPU 对抗仍用 300 mm 车体，Mini 麦轮版外宽设计 294 mm，按[外列棋对照](../hardware_v3/contact_fit/width.md)复测推板端部。

## 仅复现车端时

解压后从有 README.md、models、strategy_v2 的那一级目录运行命令。已有模型不必重新训练。只读调试用一台电脑就能跑，无需底盘、相机、GPU 或串口。包内不含驱动指令的下发接口。使用支持 ArUcoDetector 的 OpenCV，桌面离线环境与 Pi 采集环境分开。

```powershell
python -m pip install -r requirements.txt
python -m strategy_v2.end_verify
python -m strategy_v2.adapt_verify
python -m hardware_v3.verify_stack
python -m rival_vision.verify
python -m hardware_v3.force.dryrun
```

在完整研究工程中，前两个验收命令也可以从工程根目录运行，会校验并临时解出已有的基础模型。以下车端例子按联调包里的模型目录编写。G6 只在金球开始后给出阶段预测，不能再同时安装 G5。

```python
from strategy_v2.end_live import EndLivePolicy
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.g6_live import install

policy = EndLivePolicy("red")  # 默认跟随原策略，只记录模型建议
loop = SensorLoop(policy)
watch = install(policy)
# 每一轮把相机、雷达和定位的原始曝光/采样时刻送到同一比赛时钟。
# 下面仅为静止数据，实际观测由本车生产者替换。
for i in range(744):
    t = i * .15
    loop.pose(t, (450., 1000.))
    loop.camera(t, {"units":"mm", "frame":"field", "pieces":[]})
    loop.radar(t, (2250., 980.), (0., 0.))
    action = loop.tick(t + .04)
print(policy.end_history)
# 先停止生产者、清理旧帧并重置相机和位姿历史，再切换到金球并回零时钟。
loop.reset(golden=True)
watch.reset()
```

1. 首个窗口为 [102.00, 102.15) 秒，下一窗口为 [111.00, 111.15) 秒。只有连续积累八次历史且当拍有新预测时才比较。控制周期 150 ms，预测周期 300 ms。丢帧、超时或错过时间窗时不会补发动作。开局从零计时，不能把推理开始时间当作送达时间。
2. 回放中显式使用 `EndLivePolicy("red", enable_endgame=True)` 才会执行选择。首步“试探”在门前引离、在我方附近逼回、其余位置清门。9 秒后重新观测再决定继续、清门或送棋。中间执行器仍每 150 ms 检查对手回撤、离门和我方危险。第二次决策的观测可能因第一步选择不同而变化。
3. `end_history` 按次记录候选动作、条件胜率、扣除分歧后的优势、对手三秒方向、相对继续时的变向估计以及实际执行的动作。模型输出是仿真估计。只有相较延续动作的预期优势扣去半个模型间标准差后仍超过 1.5 个百分点才建议换招。分歧折扣没有覆盖率保证。
4. 单独对比守门实验时使用 `from strategy_v2.release_live import ReleaseLivePolicy`，然后替换成 `ReleaseLivePolicy("red", exit_mode="observe")`。此模式只记一条 `policy.record`，守门且估计落后的局面可以另跑 `probe` 或 `direct`。两套控制器互斥。台架只看日志。
5. `from strategy_v2.end_alt_live import RidgePolicy` 是 NumPy 对照。它在 429 维车端向量上比较相对优势，接口为 `RidgePolicy()(j, x)`，j 取 0 或 1。它不自行读传感器，也不自行切换策略。
6. 金球日志取 `watch.history`。正常观测时依次记录 3.90、5.10、6.00、7.95 秒。第一段需要 3.30 秒的姿态。评估时只把 600 ms 速度变化当作提示，不用预测自动改为直推。

## 到货前先验证什么

- [前桥与打印说明](../hardware_v3/near/README.md)和[双摄时钟](../hardware_v3/field/D54.md)适用于 D54。底盘四孔仍待实测。额外的外置相机、砝码和工装不随车参赛。
- [手推和固定台架](../hardware_v3/contact/README.md)、[采集与标定](../hardware_v3/force/README.md)、[配套零件表](../hardware_v3/force/BOM.csv)和[滑动阻力换算](../hardware_v3/contact_fit/README.md)按顺序阅读。固定模式测止挡受力。手推模式才结合棋子位移验证滑动。仅在车轮驱动断电时做缓慢手推试验，严禁电机撞台。先做空载和标定，实验停止条件按工装说明执行。
- 完整 GPU 训练、对抗重跑与统计复核仍在研究工程内。本联调包保留 CPU 必需的模型和实用工具，以及供摩擦核查脚本读取的部分仿真源码。MuJoCo、CAD 和硬件采集需各自的依赖。
