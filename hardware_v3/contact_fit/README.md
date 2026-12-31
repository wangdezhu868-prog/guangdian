# 用手滑台实测棋子滑动阻力，再核对推棋仿真

**现阶段没有实测棋重、空滑台运动及带棋运动记录，不能给出实车摩擦系数。** 本目录提供一条从原始数据到 CPU MuJoCo 模型的校准路径。所有数值核验只针对现有仿真和合成数据。没有修改比赛代码、原始实验或已有模型，没有调用 GPU 和采集硬件。

[实验清单模板](measurements.example.json) · [参数拟合](fit.py) · [MuJoCo 适配](simulation.py) · [原项目物理核验数据](cpu_probe.json) · [联测](test_fit.py)

## 先弄清哪些参数生效

1. [win_lab/warp_match.py](../../win_lab/warp_match.py) 的实战场是 32 枚棋、两台车的平面模型。重力为零，场内没有地板几何体。球形碰撞代理锁定高度，单枚惯量按 Ø67 × 17 mm、30 g 圆盘给定。车板宽 300 mm，和 [D54 实车设计](../near/README.md) 的 294 mm 相差 6 mm。受力计算每 5 ms 一次。对棋子的地面减速来自 `_drive` 向 `qfrc_applied` 写入的外力，μ 写死为 0.32。[device_arena.py](../../win_lab/device_arena.py) 调用同一内核。[game/match.py](../../game/match.py) 的本机版本也固定了 30 g 和 0.32。
2. [strategy_v2/arena_v2.py](../../strategy_v2/arena_v2.py) 使用同一平面几何，但 `_drive_v2` 读取 `dr_params[w,0]`。关闭域随机化时该列为 0.32。传入 `DomainRandomizationConfig` 时才按配置采样，现有默认上下界为 0.24 和 0.40。构造和 reset 都会重新设置，`dr_config=None, use_default_dr=False` 会恢复固定值。实测参数要传入实际调用的 reset。仅改 XML 的棋子 friction 或某个报告里的数字都不会改变这个地面外力。
3. [win_lab/gpu_physics.py](../../win_lab/gpu_physics.py) 是四枚圆柱的三维验证模型，存在真实碰撞地板，重力 9.81 m/s²，步长 4 ms。地板 μ=0.32、棋子 0.30、车板 0.45，几何优先级均为 0。MuJoCo 的动态接触对在同优先级下默认逐项取较大值。因此地板单独下调到 0.12 时，接触实际仍用 0.30。独立导出的 cylinder.xml 给地板 priority=1，只让地板接触采用它的参数；车板与棋接触仍为 0.45。该策略在本例两材质沿用相同约束设置时适用。若改用显式 pair、其他混合规则或不同材料的 solref/solimp，需重查实际接触。详见 [MuJoCo 接触参数混合](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)。
4. 两套几何默认 condim=3，仅有法向与两个切向约束。后两项扭转、滚动摩擦参数不会以独立接触力矩生效；切向力仍可通过力臂改变自转。平面内核另行施加转动阻力，采用均压实心圆盘近似 `2 μ m g R / 3`。本实验没有测扭转或静摩擦，不能把拟合结果当成已验证的自转、棋间摩擦、板面摩擦或麦轮附着。见 [MuJoCo 接触维数与摩擦量纲](https://mujoco.readthedocs.io/en/stable/computation/index.html#contact)。

### CPU 实验

使用 `mujoco==4.0.1`。四圆柱模型先静置 80 步，再对一枚棋逐步设置 +X 速度 0.071 m/s，略过前 25 步，对随后 250 步沿 X 的约束反力取时间平均，包括瞬时失去接触的零值。下列都是程序探针输入，读数不能用作真实棋盘建议值。

|要求的地板 μ|地板 priority|接触实际 μ|车板接触 μ|平均反力 N|零阻力步数 / 250|
|---:|---:|---:|---:|---:|---:|
|0.32|0|0.32|0.45|0.09379|72|
|0.12|0|0.30|0.45|0.08840|69|
|0.30|0|0.30|0.45|0.08840|69|
|0.12|1|0.12|0.45|0.03535|45|
|0.50|0|0.50|0.45|0.14655|72|

平面模型在无其他接触时，滑动阻力大小为 `m × min(速度/步长, μg)`。在 0.32 m/s 初速下，用原项目场景构造器、相同的逐步阻力公式和 CPU MuJoCo 比较自由滑动。还从源代码提取两个 Warp 函数的盘分支，用 NumPy 标量执行来复查公式。此处未运行 Warp CUDA 内核，不能证明 GPU 求解器完全一致。

|输入 μ|原 win_lab 阻力 N|ArenaV2 阻力 N，30 g|自由滑动距离 mm，30 g 与 45 g 相同|
|---:|---:|---:|---:|
|0.12|0.094176|0.035316|42.696|
|0.24|0.094176|0.070632|20.951|
|0.32|0.094176|0.094176|15.519|
|0.40|0.094176|0.117720|12.258|

同一 μ 下质量从 30 g 增到 45 g，阻力随质量增大 50%，自由减速度保持不变，推一带棋时的总负载会改变。速度仅 5 mm/s 时，最后一步停车限幅把 30 g 单棋的滑动阻力截到 0.030 N。不可据极低速段倒推仿真 μ。在本项目中，场地和视觉常用 mm，MuJoCo 使用 m、kg、s、N、N·m。把称得的克数乘 0.001 才能带入模拟。

## 实测步骤

沿用[手推测力底座](../contact/README.md)和[力与俯拍采集包](../force/README.md)。请只在水平桌面轻推，保持限位悬空。先按原工具的 `hand_sled` 校准程序得到 `cal_s1/stages.json` 和 `S1.json`，保存同次去畸变模型 `topA.json`。固定止挡模式量末端反力，不能反推自由滑动阻力。

1. 秤上单独称取**带纸标及胶的那一枚棋**，记录质量和秤误差，勿把滑台质量计入。每种表面、棋子或速度档分别做一份清单。建议另称裸棋以检查贴标增重。
2. 每对包含一次空滑台移动和一次单棋移动，至少三对独立试次，轮换先后次序。两个试次都录 `--mode hand_sled` 与俯拍图片。每个 run 内的 empty 和 final 是静止清零，不能代替单独移动的 blank。
3. 空滑时移除棋，将 ID4 放在随 C01 刚性底座移动的轻质标架上。标架可横向伸出，但不能连接 C02、C03 或触桌，标面与固定标记同高，确保六标完整可见。带棋时让 ID4 随棋走，遮掉底座 ID4，保留同样的标架和走线。空滑用于估计感受端的动态残余偏置，整台与地面之间的滑动阻力主要经过手和底座，不能拿整台拖动力再减一遍。
4. 沿 +X 保持居中、连续、近匀速直线推进，留至少 0.8 s 的稳态片段。不要旋转、冲撞或卡住。输入 `adc_lag_ms` 只填独立测得的延迟；无数据填 0 表示不补偿。试件、水平度和空载标记三项按实物确认，不能用假设值通过检查。

把 [measurements.example.json](measurements.example.json) 复制到实验目录，填实测项和试次目录。路径相对该 JSON，读取各目录的 run.json、camera/session.json 和原始 PNG。工具从原始 ADC 和俯拍图重新计算，不接受只写结论的汇总文件。以下在项目根目录运行，输出应选未占用的文件名。

```powershell
python -m hardware_v3.contact_fit.fit trial/measurements.json --out trial/measured.json
python -m hardware_v3.contact_fit.simulation trial/measured.json --out trial/simulator
```

### 估计与误差

先复核砝码、校准哈希、仪器设置、俯拍与源数据，拒绝重复或同次开机中时间重叠的运行。沿用 force 的空载门限和连续推进判据。每个试次至少保留两个互不重叠的 350 ms 窗口，含不少于 6 次有效定位。拟合线速度，要求前进至少 8 mm、横摆不超过 3 mm、位置对直线残差不超过 1.25 mm、窗口速变不超过拟合速度的 30%。力的 P90 与 P10 差不得大于检测下限和中值四分之一中的较大者。匹配空载与带棋速度差不超过 20%，跨试次最快与最慢之比不超过 1.4。门限是试验筛选规则，未标定速度范围外不可直接外推。

每次先取稳态力中位数。每对净力等于带棋减空滑，最后按试次对取中位数。等效滑动系数为净力除以 `实测棋重 kg × 9.80665`。区间把各对的净力向两侧扩大，纳入两次校准残差、力波动和零漂、最大可见棋加速度对应的惯性项，再分别除以质量误差的上下端。是**已观察工况的工程包络**，没有 95% 置信含义；俯拍误差、水平度、转动、受力端惯性及传感器方向灵敏度还需实测。低于检测门限或下界跨零时不输出伪精确值。单次持续受力但无前进的片段只用于卡阻复核。

## 怎么接仿真

- `cylinder.xml` 用真实质量、地板优先级及测得 μ，可在 CPU MuJoCo 直接加载。`planar.xml` 同步更新 32 枚棋的质量和惯量，初始棋位仍应由原系统设置。该文件没有重力和地板，必须在每次 `mj_step` 前调用 `simulation.apply_floor(model, data, mu)`。原程序需另外提供前四个自由度的车体驱动力。
- `parameters.json` 给出原 ArenaV2 可直接接收的参数字典。按测得中值做固定 μ，或按工程包络做敏感性试验；其他扰动保持未随机化的基准。原 CUDA 代码仍使用 30 g，最多匹配自由滑动减速度。若棋重有明显偏差，碰撞和整带推力仍不匹配，请用已同步质量的 CPU 参考先核对。示例仅在既有 GPU 仿真调用处使用，本次未运行。

```python
from hardware_v3.field.session import read
from strategy_v2.arena_v2 import DomainRandomizationConfig

params = read("trial/simulator/parameters.json")
dr = DomainRandomizationConfig(**params["arena_v2_acceleration_only"])
arena.reset(seeds, dr_config=dr, use_default_dr=False)
```

### 无硬件复现

```powershell
python -m hardware_v3.contact_fit.audit --out trial/cpu_probe.json
python -m pytest -q -p no:cacheprovider hardware_v3/contact_fit hardware_v3/force
```

联测使用 force 的合成标记图、原始采样结构和负极性校准，验证三个空载配对、缺帧筛除、重复试次拒绝、合成导出拒绝、模拟力与输入力闭环。26 项通过。`--synthetic` 只产生 synthetic_check_only 字段，不能进入模拟参数导出。真实棋重、空滑和带棋记录到位前不提供实际推荐参数。
