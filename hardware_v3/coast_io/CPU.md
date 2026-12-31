# 终停与碰撞台架独立 CPU 包

这是源代码小包。解压后在含 verify.py 的目录运行，无需原项目、显卡、Warp、PyTorch 或联网服务。包内没有 Python 解释器和三方二进制轮子。已有下列依赖时可以全程断网。

## 先核验

复现环境为 Windows x64、Python 3.12、NumPy 2.4.4、SciPy 1.18.1、opencv-python 5.0.0.93、mujoco-core 4.0.1。Core 包提供运行所需的 mujoco 模块。单元测试另用 pytest 9.2.0。建议新建独立虚拟环境，避免并存多个 OpenCV 包。以下为 PowerShell 示例。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -I -B verify.py --out result.json --keep runs
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider coast_io
```

测试不是必需步骤。只运行主流程时安装 requirements.txt 即可。若机器没有网络，在相同系统、架构和 Python 版本的联网机器上先准备 wheelhouse，复制到离线机器后安装。

```powershell
py -3.12 -m pip download --only-binary=:all: -r requirements-test.txt -d wheelhouse
.\.venv\Scripts\python.exe -m pip install --no-index --find-links wheelhouse -r requirements-test.txt
```

已有 CPU 环境时直接执行 `python -I -B verify.py`，无需写入结果。若使用 --out 或 --keep 应指定新路径。verify 先核对文件清单，再重跑全部 23 条合成轨迹。结果完全相同时显示 exact equality: True。不同平台浮点细差允许绝对误差 1e-6 或相对误差 1e-8，模型 JSON 摘要不同会使完全一致标记变为 False。若脚本抛出错误，先核对文件清单、软件版本和算例名字。

## 独立版边界

- [GUIDE.md](GUIDE.md) 给出命令、实拍安装、测量限制、拟合与留出说明。上面的 runs 可替代指南中的 trial 目录。主流程为 `python -m coast_io.dryrun --out result.json --keep runs`，后续可逐项运行 analysis、transfer fit、contacts、verify。合成轨迹只用于复现程序，不能替代实车标定。
- 标定、采集脚本及印刷模板随包。实际采集在独立 Pi 安装系统 Picamera2 与 libcamera，按 GUIDE 的 field.record 和 capture take 操作。可搬运 raw.y8、metadata.json、镜头与实测配置到桌面离线分析。台架实体、装配 CAD 和赛中策略均不随包分发。
- 固定场地 [field.xml](coast_io/field.xml) 来自原模型工厂，源文件和场地摘要在 [source.json](coast_io/source.json)。原版运行时核对项目源码。本包以导出时的快照和清单代替运行时项目文件读取，实际加载前仍强制核对 XML、时间步和 MuJoCo 版本。原模型变更时须从完整工程重新导出。
- 台架辅助函数按原代码提取，保持原始镜头、时间、坐标和训练留出格式。快照不含比赛控制、原生 CUDA 求解器或实时闭环。程序不改比赛参数。
