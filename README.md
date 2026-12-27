# 光电赛 · 四面推棋车

当前主线为 294 mm 固定航向麦轮车。相机提供局部观测，规划器按一次接触能推动的整片棋子估值，并结合对手位置选择拦截、抢棋和回防。

先看 [比赛运行时](src/match_runtime/runtime.py)、[动作选择](src/match_runtime/policy/actor.py) 和 [配对核验记录](src/match_runtime/policy/verification.json)。在原项目已配置依赖和本地资产的 Python 环境中，从仓库根目录运行离线回放。

~~~powershell
python -B -m src.match_runtime.runtime
python -B -m src.match_runtime.runtime --team white --golden
~~~

strategy_v2、rival_vision 和 hardware_v3 为当前代码提供依赖。训练输出、全量回放、设备标定数据、厂商资料和未提交的改动保留在本机。原生感知依赖本地 strategy_v2/results/whole294/mini294_full_lab.zip。实车运行前须采集相机、航向、推板与制动参数。仿真结果只用于比较策略。
