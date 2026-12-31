# RTX 4060 批量推棋的速度与接触误差

256 个独立场景各推进 2 秒物理时间，共 128,000 个世界步。MuJoCo Warp 在 RTX 4060 Laptop 上耗时 0.252 秒，同一个 MuJoCo 场景用 Ryzen 7 7840H 单线程串行推进耗时 1.348 秒，实测加速 5.35 倍。减到 32 个场景后，CPU 快约 37 毫秒。

| 并行场景数 | 每场步数 | GPU 推进 | CPU 串行推进 | CPU 耗时 / GPU 耗时 | GPU 世界步 / 秒 | GPU 准备 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 500 | 0.2053 s | 0.1679 s | 0.82× | 77,930 | 2.12 s |
| 256 | 500 | 0.2521 s | 1.3479 s | 5.35× | 507,823 | 0.70 s |

GPU 准备包括载入模型、预热一次、创建干净初态和捕获 CUDA Graph。GPU 推进计时含速度切换、500 次 graph launch 和最后显式同步，两组均单次计时。两组使用同一 MJCF 和相同的 4 ms 步长。32 场的 128 枚棋与 256 场的 1,024 枚棋分别参与终点对照。表内未计神经网络、动作规划、场地计分或数据落盘。该次系统也在进行整场模型开发，未锁定系统负载或 GPU 频率。[32 场原始记录](results/gpu_physics.json) · [256 场原始记录](results/gpu_physics_256.json)

## 真实接触在什么位置开始分歧

车体为 300 × 300 mm 方板，车有两个平动自由度，航向固定。棋为直径 67 mm、高 17 mm、质量 30 g 的圆柱，有水平、竖直和偏航自由度。重力使棋落在平面上，车与棋、棋与棋、棋与地面均由 MuJoCo 接触求解器处理。车的质量取 1.8 kg，速度执行器的单轴推力限幅为 3.24 N。棋与地板、推板、其他棋之间的滑动摩擦系数分别取 0.32、0.45、0.30。材料参数有待用实车测量。

四枚棋心横排，相邻间距 70 mm。各场将整排横移 0–85 mm，既覆盖整排在挡板内的情况，也覆盖最外棋从板端擦过或完全错过的情况。车以 0.32 m/s 正推 1.6 秒，再给零速度指令 0.4 秒。256 场测得：

- 居中时 GPU 上四枚棋均前进 266.3 mm，横移最大 0.15 mm。Pymunk 对应结果为前进 274.1 mm，横移约 0 mm。
- 当最外棋起始中心超过板端 40 mm 时，三种实现的这枚棋都停在起点。这一场的棋半径为 33.5 mm。
- GPU 与同一 MJCF 的原生 CPU 解对比，棋心终点距离误差的中位数为 0.23 mm，95 分位为 15.30 mm，最大为 75.67 mm。1,024 个终点中有 15 个差异超过一个棋半径。最大差异对应棋心起始位置刚越过板端 0.33 mm，GPU 预测该棋前进 261.3 mm，CPU 预测前进 187.6 mm。
- GPU 与项目 Pymunk 模型的终点距离差，中位数 7.94 mm、95 分位 15.77 mm、最大 206.70 mm。Pymunk 的地面摩擦和车辆速度控制有不同实现。门线、板端附近的战术还须用实车和两种引擎交叉检验。

正式两组的牛顿迭代上限为 32，线搜索上限为 40。程序逐场读取累计诊断标记，两组所有标记均为零；同时验证每场时钟推满 2 秒，终点数值有限且正中四棋实际均移动超过 200 mm。初次试跑采用 24/8 次上限，首次编译及预热耗时 66.2 秒，运行出现线搜索上限提示。该条记录单列归档。[初次试跑](results/gpu_physics_initial32.json) · [MuJoCo Warp 官方使用及数值精度说明](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html)

## 在项目根目录复现

本机为 Windows、CPython 3.13.5、NVIDIA 驱动 560.94。GPU 虚拟环境位于 `win_lab/gpu_physics_env`，复用本机已有的 NumPy，并通过项目自带的 `contact_model` 读取 Pymunk。场景、三种推进方式及对照结果均可在脚本和逐场 JSON 中检查。[实验源码](gpu_physics.py) · [MuJoCo Warp 上游](https://github.com/google-deepmind/mujoco_warp) · [Pymunk 模型](../contact_model/README.md)

```powershell
python -m venv --system-site-packages win_lab/gpu_physics_env
win_lab/gpu_physics_env/Scripts/python.exe -m pip install mujoco-core==4.0.1 mujoco-warp==4.0.1 warp-lang==1.17.0
win_lab/gpu_physics_env/Scripts/python.exe -m win_lab.gpu_physics --worlds 32 --out win_lab/results/gpu_physics.json
win_lab/gpu_physics_env/Scripts/python.exe -m win_lab.gpu_physics --worlds 256 --out win_lab/results/gpu_physics_256.json
```

这个基准覆盖一车四棋的短推和板端敏感性。整场两车 32 棋增加了墙、车间约束和长时间接触，完整比赛速度须以整场实测为准。
