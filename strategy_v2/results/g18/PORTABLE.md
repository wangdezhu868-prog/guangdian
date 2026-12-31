# G18 单车建议接口

在解压目录执行 python -B -I smoke.py。需要 Python 3.10+ 和 NumPy。自检包含历史真实观测的保持原路、提前改线、提前否决、晚改，以及观测缺失、时点错误和非有限数据。包内的测试数据来自旧赛程，仅用于验收代码。不会加载 CUDA、Torch、仿真器或训练库。

~~~python
from strategy_v2.g18_live import Adviser

adviser = Adviser()
adviser.reset()
advice = adviser.query(20, local6, tracks6, cmd5, side, state)
if advice["skill"] is not None:
    skill = advice["skill"]
elif advice["next_tick"] == 24:
    # 在 3.60 秒发令前用新窗口再次查询。仅在比赛仍有效时调用
    pass
~~~

每局开始必须 reset。单拍 0.15 秒，20 与 24 分别对应 3.00 和 3.60 秒。先检查真实时钟、传感器对齐、校准和技能合法性。输入缺失或失信时放弃介入。安全停机优先。接口只返回建议，不触发电机。

| 参数 | 形状 | 要求 |
| --- | --- | --- |
| local6 | 6 × 28 | 第 t−5 至 t 拍的 [局部状态](strategy_v2/g7_options.py)，包含本车位姿变化、执行状态与对手估计 |
| tracks6 | 6 × 32 × 6 | 同六拍的相机棋子轨迹，场地 x、y 毫米坐标、棋色估计、棋值估计、年龄秒、置信度，空槽年龄为负 |
| cmd5 | 5 × 2 | t−5 至 t−1 拍本车已下发的 vx、vy，单位 m/s，绝不能传本拍或对手命令 |
| side | 整数 | 红 0，白 1 |
| state | 6 | 规划器对技能 0、2、10 的预计时长，不可行填 10000，随后为当前技能、原 PPO 拟选技能和切换位 |

若第 20 拍已经出现 G11 首次换线机会，G18 无论执行或否决均结束，不允许第 24 拍再次查询。只有第 20 拍未出现机会时才可能走第二次判断。没有机会时 win_change、flag_change 与 opponent 为空。识别到机会后，opponent 给出 0.6、1.2、2.4 秒后的两条路径方向分布。方向类别取 order 的顺序，含已经终局。changed_while_active 是两条路径仍在比赛且对手主轴指令方向不同的联合概率，change_given_active 为两条仍在比赛条件下的估计。它们描述仿真行为，无法直接读取对方的意图。

模型只支持原 G11 提议的合法动作和这个固定时机。不可拿它评价任意动作、未见过的传感器配置或连续多次换线。权重和历史来自 294 mm 双车仿真，实车尚待验证。
