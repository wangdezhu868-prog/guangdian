# 在本机 RTX 4060 上跑推棋

机器上的 NVIDIA GeForce RTX 4060 Laptop 有 8 GB 显存。以下命令都从工程根目录执行。两个 GPU 环境分别为视觉和 MuJoCo Warp 提供依赖。

| 工作 | GPU 计算 | CPU 计算 |
|---|---|---|
| [按局势换打法的新联赛](自适应打法.md) | 初始化棋阵、刚体动力学、模拟观测与跟踪、双方选路和换打法、裁判、策略搜索和结果统计 | 发起 GPU 调用、文件读写 |
| 相机驱动的对抗 | Ultralytics YOLO11n 的 FP16 前向与检测 | 合成画面、透视校正、棋心跟踪、规划、Pymunk 物理和计分 |
| 早期 48 场 GPU 物理对抗 | MuJoCo Warp 的车体与棋子动力学、接触求解 | 带噪局部观测、双方战术和路径、裁判结算 |
| 末段动作价值网络 | PyTorch 前向、反向传播与 AdamW | 读入配对局面、汇总胜负、独立核查选出的动作 |

## 图像识别

```powershell
& '.\.venv-gpu\Scripts\python.exe' neural_match.py --device cuda --red poach --white intercept --seed 9200 --out win_lab/results/neural_gpu
& '.\.venv-gpu\Scripts\python.exe' analyze_frame.py vision/example/camera.png --calibration vision/example/calibration.json --team red --robot 200 1800 --opponent 2800 200 --device cuda --shortlist 3 --output win_lab/results/neural_gpu/frame_plan.json --map win_lab/results/neural_gpu/frame_plan.png
```

480 次车载图像推理逐次检查模型参数和检测输出均在 CUDA 上。单次检测中位数 11.77 ms，P95 为 15.95 ms。另一组固定的 12 张合成透视图给两个后端相同输入，端到端检测中位数 GPU 17.65 ms、CPU 28.21 ms。二者均检出 384 枚棋，阵营全对，分值正确 347 枚、错 9 枚、拒识 28 枚。[GPU 检测明细](results/neural_gpu/camera.json) · [同帧 CPU 检测](results/neural_gpu/camera_cpu_same_frames.json) · [整场 GPU 视觉回放](results/neural_gpu/neural_match.html) · [单帧推带图](results/neural_gpu/frame_plan.png)

## 上层策略学习

```powershell
& '.\.venv-gpu\Scripts\python.exe' -m win_lab.gpu_value
```

用 40 个训练局面的四种末段动作赛果，训练从估计分差到四个动作价值的 100 参数网络。200 轮同步 GPU 训练用时 0.66 秒。64 个留出局面上网络赢 34 局，固定末段清门赢 37 局。CPU 加载同一份权重复算后 64 次选臂完全一致。[设备记录、权重与逐局结果](results/gpu_value.json)

## 双车刚体仿真

```powershell
& '.\win_lab\gpu_physics_env\Scripts\python.exe' -m win_lab.warp_match --red poach --white intercept --seed 9200 --layouts 2 --batch-layouts 2
& '.\win_lab\gpu_physics_env\Scripts\python.exe' -m win_lab.warp_league --seed 9320 --layouts 8 --batch-layouts 8
```

每个棋阵都交换红白双方。第一条命令指定一对打法，第二条固定候选打法，对三个预设对手做相同棋阵的换边比较。每局两台 300 mm 方车保持车头角度，推动 32 枚 67 mm 棋子。每次控制间隔为 0.15 秒，期间的接触由显卡以更小的步长计算。此前公布的 1,520 场参考联赛采用 Pymunk，两个引擎的成绩分别统计。[MuJoCo Warp 官方说明](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html) · [四面推棋的主联赛](results/战术联赛结果.md)

**48 场 GPU 对抗。** 固定 8 个新棋阵（9320–9327）和 3 种对手，每个棋阵换边，每批最多同时运行 16 场。48 场常规赛均走满 120 秒，20 场重新布棋打金球，均已分出胜负。每批计时相加，比赛循环共用 80.66 秒，其中 GPU 步进与同步 55.69 秒，另有 1.49 秒准备时间。常规赛控制读取带噪局部棋位，逐个物理子步为 5 ms。每局的终场 32 枚棋及比分均经独立重算，全部求解告警标志为零。[批次和逐局汇总](results/gpu_league/summary.json)

| 持续清对方门，并择机送己棋 | 清门方胜／负 | 进入金球 | 常规胜平负对近线误差敏感 |
|---|---:|---:|---:|
| 对直接抢棋 | 11／5 | 0 | 1 |
| 对中场截棋 | 10／6 | 7 | 3 |
| 对连续扫长边 | 9／7 | 13 | 1 |
| 合计 | **30／18** | **20** | **5** |

30/48 对应 62.5%。按棋阵重抽的 95% 区间为 45.8%–79.2%。各批次观测到的棋面侵入墙体最大深度为 2.1–3.1 mm。用同批的最大深度作门线敏感带，23 局有近线棋，其中 5 局的常规胜平负可能改变。这个检查只分析终场边界，不能替代动作全过程的实车标定。核查原始终场坐标、门线敏感棋和金球记录可打开各组结果。[对直接抢棋](results/gpu_league/poach_vs_direct.json) · [对中场截棋](results/gpu_league/poach_vs_intercept.json) · [对连续扫边](results/gpu_league/poach_vs_sweep.json)

另一个基准只测一辆车推四枚棋的接触开销。32 个并行棋阵各走 500 步，GPU 热运行 0.205 秒，同模型 CPU 串行 0.168 秒。扩大到 256 个棋阵后，GPU 为 0.252 秒，CPU 串行为 1.348 秒，相当于 5.35 倍吞吐。256 组中 GPU 与同模型 CPU 的最终棋心差中位数为 0.23 mm，P95 为 15.30 mm；与 Pymunk 比较，中位数为 7.94 mm，极值为 206.70 mm。该速度比适用于这组一车四棋的热运行，实车墙面和板端接触仍需标定。[32 组微基准](results/gpu_physics.json) · [256 组微基准及逐棋终点](results/gpu_physics_256.json)
