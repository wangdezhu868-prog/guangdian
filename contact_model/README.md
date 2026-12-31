# 300 mm 四面平推板的接触仿真

车体建成 300 × 300 mm 正方形，四条边均可正推。车心速度有 x、y 两个独立分量，合速度受限。理想航向闭环用固定偏航角近似。尺寸对应当前车体设计，规则中的 300 mm 场地围挡高度是另一个量。正式实车仍需把推板、线缆和传感器算入整车外廓。

## 开源物理与实验依据

采用 MIT 许可的 **Pymunk 7.3.0**。本机包的运行时报告底层为 Munk2D 2.0.1，提交 `ade7ed72849e60289eefb7a41e79ae6322fefaf3`。盘是 67 mm 圆刚体，车是刚体矩形，场地四边是固定线段。接触法向、摩擦冲量、盘自转和多物体接触链由引擎求解。[上游版本和许可](https://pypi.org/project/pymunk/7.3.0/) · [引擎接触参数](https://www.pymunk.org/en/latest/pymunk.html#pymunk.Arbiter.friction)

车的执行器与棋底平动摩擦沿用了上游 `tank.py` 的做法，即通过零偏差纠正、限力的枢轴关节跟随参考体或地面。车的牵引上限设为质量乘最大加速度，平移负载会影响跟随。棋底阻力上限取 μmg，转动阻力上限取均匀圆盘底面纯自转的 2μmgR/3。平移和自转分别限幅，混合滑动时属于近似。盘与盘、盘与推板、盘与墙的有效摩擦可各自修改。所有接触均采用零恢复系数。[Pymunk 官方示例索引](https://www.pymunk.org/en/latest/examples.html#tank-py) · [Chipmunk 原始 Tank 示例](https://github.com/slembcke/Chipmunk2D/blob/master/demo/Tank.c)

Lynch 与 Mason 在 *The International Journal of Robotics Research* 的稳定推送研究分析了接触形状和推动方向如何决定单个刚体能否持续贴合推具。圆盘与平板正推时受力方向可过圆心，端点接触及后排棋的盘间接触须另外验证。这里分别测三种工况。多圆盘棋堆的统计结果来自下面给出的仿真。MIT MCube 的 IROS 实验数据把接触位置、速度、加速度与材料分开记录，可作为同批实物棋标定实验的设计参考。[Lynch 与 Mason，IJRR 1996](https://robotics.northwestern.edu/research/publications/stable-pushing-mechanics-controllability-and-planning.html) · [Yu 等，IROS 2016 实验和开放数据](https://mcube.mit.edu/push-dataset/index.html)

## 620 次单推的结果

车心要求直行 1100 mm，速度上限 320 mm/s，到终点减速并留 0.5 秒静止。名义参数取车质量 1.8 kg、单棋 30 g、板–棋摩擦系数 0.45、棋–地 0.32、棋–棋 0.30、棋–墙 0.30，物理频率 120 Hz。以上参数是可替换的假设。所有布局四向旋转复跑，复杂布局使用 12 个独立种子。

| 名义参数下的起始工况 | 仿真结果 |
|---|---|
| 单棋，棋心距推板中线 0、100、145 mm | 三种偏移均前进 913.05 mm，平均横移 0.00 mm |
| 单棋，偏移 155 mm，越过板端 5 mm | 仍前进 912.56 mm，横移 0.69 mm，结束时棋心仍在推板端部外侧 |
| 单棋，偏移 165 mm，越过板端 15 mm | 前进 60.13 mm，横移 18.73 mm，随后脱离 |
| 单排 4 枚，横向相邻棋心间距 72 mm | 四个方向每次 4/4 留在板前，平均横移 0.00 mm |
| 4–3–4 三排共 11 枚，棋心带 ±1 mm 扰动 | 平均 11 枚被带动，终点板前带内留 9 枚 |
| 中央 32 枚随机棋阵 | 平均带动 25.98 枚，推进终点前方的有 13.00 枚，其中板前带内 12.27 枚 |

“带动”按终点与初始棋心相距超过 2 mm 判定。“板前带内”要求终点棋心在推板正面平面之前（1 mm 数值容差），横向在 ±150 mm 内。随机阵起步时整个棋盘投影横向都在推板宽度内的棋，共计 640 个方向观测；终点留在板前带内的有 548 个，占 85.6%。四个方向用同一布局旋转，独立随机棋阵数为 12。此处棋子是否进入板前带和官方球门得分是两个独立统计量。[逐次实验](results/push_trials.csv) · [完整参数、版本和结果](results/summary.json)

同样的随机阵，仅将板–棋摩擦改为 0.15／0.80，原本完全覆盖的棋分别保留 530/640、548/640；仅将地摩擦改为 0.18／0.55，分别保留 536/640、548/640。三排棋对板面材质更敏感，低板–棋摩擦时平均保留 7.27 枚。这些差异可通过相同起始棋阵的实车重复推送检验。

## 复现与集成

在仓库根目录运行。当前 Windows CPython 3.13 机器已下载固定版本，包在本目录的 `.deps`，其 MIT 许可随包保存。其他平台或 Python 版本请安装对应 wheel。

```powershell
python -m pip install -r contact_model/requirements.txt
python -m unittest contact_model.test_contact_model -v
python -m contact_model.verify_push --seeds 12
```

```python
from contact_model import Arena, Config

game = Arena(seed=6100, config=Config(plate_mu=0.45, ground_mu=0.32))
game.step((300, 0), (0, -200))
print(game.score(), game.snapshot()["cars"])
```

控制周期与开源物理子步分开，接口与工程中的规则引擎一致。外部覆盖 `game.pieces` 或 `game.cars` 后应调用 `game.rebuild()`。车载帧前瞻可在重建后调用 `game.ignore_car("white")`，屏蔽未观测对手的碰撞。实际双车比赛保留双方碰撞体。`game.pieces_settled()` 检查所有棋心是否停止平移。终场到时冻结车位，允许棋子在地面摩擦下被动停稳，再读取官方分数。相互卡住时仍使用原规则引擎的裁判复位代理。

实测时可先用滑行初速与停止距离估计地面动摩擦，再以不同端部偏移、前排棋数量和速度拍摄重复推送，记录保留下来的棋和停点。实物的推板倒角、胶条、底边离地间隙、棋子倾覆／叠放和车头偏差会影响接触。当前几何限定于刚性直板、圆盘和二维运动。
