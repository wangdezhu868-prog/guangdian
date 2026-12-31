# 光电赛研究交接

本次快照从本地 `fix/h750-supply-routing` 的 `7b03d5d` 加上当时工作区内未跟踪、被忽略的自研文件整合而成。GitHub 的提交号和本地历史独立。以 [首页](README.md) 和 `src/match_runtime` 为准。历史交接、实验报告和旧提示词保留当时口径，其日期、旧路径和版本优先级不代表当前配置。

## 从哪里继续

| 任务 | 入口 | 对应证据或约束 |
| --- | --- | --- |
| 实时决策 | [V3 运行时](src/match_runtime/runtime.py)、[高层选项](src/match_runtime/policy/actor.py)、[整片查表](src/match_runtime/planner/lookup.py) | [训练和验收分片](src/match_runtime/runs/windows)、[配对报告](src/match_runtime/policy/report.py) |
| 动态守门、对手建模与多步对抗 | [动态守门](strategy_v2/动态守门与出击实测.md)、[多模态实验](strategy_v2/多模态实时推棋实测.md)、[V2 交接](赛题一策略V2交接文档.md) | [早期策略](win_lab/README.md)、[开局博弈](policy_lab/README.md)、[接触模型](contact_model/README.md) |
| 视觉与定位 | [棋子网络](vision_net/README.md)、[几何标定](vision/README.md)、[对手双摄](rival_vision/README.md)、[定位](LOCALIZATION.md) | 初始模型及微调摘要见 [weights.json](vision_net/weights.json)，原厂或赛事素材另取 |
| 游戏 | [弈锋开发与操作](game/README.md)、[界面源码](game/web)、[比赛服务](game/server.py) | 含前端构建产物、锁文件、截图和测试。修改界面时才需 Node.js |
| 机械 | [轻量车体 STEP](hardware_v3/mechanical/light/mounted.step)、[试片](hardware_v3/mechanical/light/stl/00_fit_coupon.stl)、[相机台架](hardware_v3/bench/README.md) | 车底孔位留待实测。另含 STL、DXF、3MF、打印图、标定夹具与传感器模型 |
| 电路与施工 | [四路 DM-S2325](hardware_v3/electronics/dm_s2325.md)、[H750 复核](hardware_v3/electronics/h750/README.md)、[开源板来源](output/小车驱动板开源参考/来源.csv) | [早期采购核对单](output/pdf/赛题一整车采购与制板核对单.pdf)、[小车资料笔记](小车资料整理/README.md)、[实车标定](src/match_runtime/calibration) |

## 复现顺序

1. 先跑[首页](README.md)三条核验命令。报告应显示原始分片核验通过，随机组与 80% 制动组分别有 1022、1017 对有效整场。主验收仍未通过，回放结果不代表实车胜率。
2. 在仓库根目录执行下方回归。标量与张量一致性测试另需 Torch，只有运行回放和游戏时可省略。已有 CUDA 版 Torch 2.13.0 的设备可以直接执行 pytest。游戏使用本地 WebGL 2 浏览器。动态合成摄像头回放按原实验依赖 Windows 仿宋字体 `C:/Windows/Fonts/simfang.ttf`。缺字体时仍可先复算报告、运行游戏。
3. 以 `main` 为起点新建研究分支。整周期 BR2 草案单独保留在 `exp/v3-controller`，对应本地 `85d2513` 的 9 个变动文件。该分支沿用旧基线权重和旧验收记录，须按新划分重训并独立核验。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-test.txt
& $py -B -m pytest -q -p no:cacheprovider src/match_runtime/tests game/test_server.py game/test_match.py vision_net/test_infer.py
~~~

### GPU 训练

原机使用 Windows、Python 3.12.13、RTX 4060 Laptop、PyTorch 2.13.0+cu126、MuJoCo 与 MuJoCo Warp 4.0.1、Warp 1.17.0。训练资源检查使用 Windows API。先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装适配驱动的 CUDA 版 Torch，再执行下面的命令。GPU 重跑有硬件和数值差异，先检查显存、内存和磁盘。保留已核验分片，换新输出路径启动，避免复用旧断点。

~~~powershell
& $py -m pip install -r requirements-gpu.txt
& $py -c "import torch, warp, mujoco_warp; print(torch.__version__, torch.cuda.is_available())"
& $py -B -m src.match_runtime.policy.train verify --folder src/match_runtime/runs/recheck
& $py -B -m src.match_runtime.policy.report src/match_runtime/runs/recheck/paired
~~~

完整训练使用 `python -m src.match_runtime.policy.train train --folder src/match_runtime/runs/retrain`。原程序把策略导出到固定的 `policy/actor.json`，已有文件与新结果不同时会拒绝覆盖。做新实验时在独立分支或工作树中修改导出目标并保留基线。早期算法使用 [完整依赖](requirements.txt)，YOLO 微调另见 [视觉说明](vision_net/README.md)。CAD 构建请单建环境安装 [机械依赖](hardware_v3/mechanical/requirements.txt) 或 [台架依赖](hardware_v3/bench/requirements.txt)，CAD 的 NumPy 版本区间与 V3 不同。

### 按需恢复历史研究数据

[Release](https://github.com/wangdezhu868-prog/guangdian/releases/tag/research-7b03d5d) 有 23 个独立压缩包，203 份原始文件，下载合计 7,184,042,244 字节。查 [逐文件清单](tools/research-data.json) 可按相对路径定位对应包。恢复程序仅使用 Python 标准库，核验包和文件 SHA-256，拒绝覆盖内容不同的文件。建议在 NTFS 短路径操作，全部恢复预留 10 GiB 以上。多次运行会跳过校验一致的文件。

~~~powershell
& $py tools/restore_research.py --list
& $py tools/restore_research.py optical-whole294-01
& $py tools/restore_research.py optical-whole294-01 --verify
# 全部取回时使用 --all，已有离线包时加 --from-dir D:\Downloads
~~~

## 公开范围与来源

- 运行时 `strategy_v2/results/whole294/mini294_full_lab.zip` 只保留原包内 59 个 `models/` 成员。逐件比对字节一致，校验入口为 [bundle.json](strategy_v2/results/whole294/bundle.json)。其 original_bundle 记录原大包摘要，旧文档中完整套件的打包自测仍指向原版本。
- 原版竞赛 PDF、Mini 与 F32C 厂包、登录信息、老师提供的 UniBoard、衍生 EDA 工程和制板文件须从各自授权来源取得。H750 目录留有自有核对脚本、修改记录和审计数据。没有对应内部板件时无法复做该板的生产检查。外部 VinXiangQi 对照权重与截图按[评测说明](external_eval/README.md)获取。
- 不分发 Python 环境、依赖目录、驱动、原设备标定和个人日志。部分早期文档中的本地包、第三方材料、历史嵌套交付 ZIP 和可再生缓存未随仓库分发。游戏由当前代码启动，旧版捆绑 Python 的 Windows 包不随仓库发布。
- [Ultralytics 许可](vision_net/LICENSE-ultralytics.txt)和[模型来源](vision_net/weights.json)随附。MuJoCo Warp 改编部分保留上游声明及[许可](strategy_v2/LICENSE-mujoco-warp.txt)。游戏的 Three.js 和字体许可见 [game/dist](game/dist)。公开访问不改变原有第三方许可。
