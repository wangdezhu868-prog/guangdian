# 固定板和短拨共用回位控制的对照

**优先验证现有航点跟随器按 40 ms 更新回位速度。** 在同一组理想反馈的单棋条件下，固定板回位并停稳的中位数从 2.165 秒降为 1.630 秒。只在离开球门的返程更新底层速度，选棋、入门和反向切换仍由 150 ms 上层决定。这项结果没有修改车端速度或发送逻辑。

[本轮逐项结果](return_study.json) · [原始试验](release_window.json) · [离板前后原片核验](goal_check.md)

## 对照方法

- 沿用 [MuJoCo 中的 294 mm 固定板](short_play.py)，两侧都从距门前线 100 mm 的中央单棋开始。目标车中心距端墙 750 mm，位于场内。要求距目标小于 35 mm，车速小于 30 mm/s，棋子停稳且整枚入区。稳定状态须保持到仿真结束并覆盖至少末 100 ms。总窗 3 秒。短拨用假设的离板状态，另扣 150 ms 准备时间。没有真实装置、障碍车或同时推多枚的验证。
- 摩擦取 0.24、0.32、0.40，距离误差为 −15、0、+15 mm，离板速度乘数为 0.92、1、1.08，方向误差为 −4°、0°、+4°。每种控制和时序各有 81 个短拨状态。固定板只有前两项起作用，9 个不同状态在表内配对复用。12 种工况共运行 1,080 次轨迹。原 150 ms 组的两臂逐项复现旧结果，每一组固定板改变方向之前的策略和切换位置保持一致。
- 采用[现有航点跟随器](../../strategy_v2/portable/skills.py)、[Ruckig 开源库](https://github.com/pantor/ruckig)和同一轨迹加[WPILib 离散速度前馈](https://github.com/wpilibsuite/allwpilib/blob/v2025.3.2/wpimath/src/main/java/edu/wpi/first/math/controller/SimpleMotorFeedforward.java#L168)。Ruckig 直接用社区版单轴二阶限制，每次从当前仿真位置和速度重算，取下一周期目标速度。前馈使用等效速度单位，取 kS=0、kV=1、kA=0.035 s，来自原模拟器的理想速度响应。没有输出电压。参考 [Berscheid 和 Kröger 的轨迹生成论文](https://arxiv.org/abs/2105.04830)。
- 统一仿真轮速预算 0.65 m/s，名义加速度 1.8 m/s²，5 ms 积分。回位更新周期 40 或 150 ms，从返程首次请求开始计时。额外等待 40 ms 的压力组在每条回位指令生效前保持上一条速度，普通入门段不变。这里能读到理想车体位置和速度，真实车需要更高频且同钟的定位和反馈。

## 中位完成时间

单位为 ms，各项顺序为固定板和假想短拨。短拨列未加准备时间。右两列给出先算每对差值、再扣 150 ms 准备时间的中位优势。没有完成的组不计算优势。

| 回位方法 | 当拍生效 | 额外等待 40 ms | 当拍优势 | 等待后优势 |
|---|---:|---:|---:|---:|
| 航点 150 ms | 2165 / 500 | 未完成 / 940 | 1490 | — |
| 航点 40 ms | 1630 / 410 | 2060 / 495 | 1035 | 1410 |
| Ruckig 150 ms | 1680 / 465 | 2100 / 500 | 1030 | 1455 |
| Ruckig 40 ms | 2510 / 625 | 未完成 / 2530* | 1735 | — |
| Ruckig 加前馈 150 ms | 1675 / 465 | 2085 / 500 | 1025 | 1410 |
| Ruckig 加前馈 40 ms | 1755 / 425 | 未完成 / 未完成 | 1140 | — |

标星项仅 69/81 个短拨条件完成，2530 是完成子集的中位数。未完成项均为 0/81，其余均为 81/81。所有条件下最终单棋均进入门内，未完成指未在 3 秒内同时达到回位停稳条件。较差的固定板回位会造成表面上更大的短拨优势。优先比较两臂完成率，再比较时间。不能据此判断真实脱板、贴地和得分。

## 复算

原环境需有 MuJoCo。新增库只用于对照，安装在项目临时目录，未更改默认 Python 环境。版本为 [Ruckig 0.12.2](https://pypi.org/project/ruckig/0.12.2/)，本机用 CPython 3.12 Windows x64 预编译包并核对发行页 SHA-256。结果已保存在本目录，重跑请指定新的输出路径。

```powershell
$py = ".\.venv-strategy-gpu\Scripts\python.exe"
# 已有 tmp/mini_ruckig 时跳过安装
& $py -m pip install --only-binary=:all: --target tmp/mini_ruckig ruckig==0.12.2
$env:PYTHONPATH=(Resolve-Path tmp/mini_ruckig).Path
& $py -B -m hardware_v3.coast.return_study --out tmp/return_check.json
& $py -B -m pytest -q -p no:cacheprovider hardware_v3/coast/test_return_study.py
```
