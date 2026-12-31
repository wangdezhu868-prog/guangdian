# Mini 前后双摄在线观察

`LiveShadow(..., trace_route=True)` 额外记录对手的网络输入、执行器估计和已提交的剩余路线。用[定位龄期与当前路线复核](route_evidence.md)检查旧画面复用。可在结束后单独比对同钟俯拍记录。

要核对对手定位是否进入主网络，构造时用 `LiveShadow(..., trace_policy=True)`。默认关闭。按[实际前向记录](policy_trace.md)区分跟踪更新、复用上次选择、技能提交与请求变化。录像可在[同钟回放](closed_loop.md)时加 `--trace-policy`。两条路径都不发包。

[LiveShadow](live_shadow.py) 可在树莓派双摄采集时用真实帧和本车定位更新对手跟踪、识棋与战术建议。程序没有串口、使能、底盘指令或速度输出。先用它检查摄像头与策略，再用[同钟录像回放](closed_loop.md)核对反馈、限速和失效。此入口没有接车验证。

## 在本机复现

从项目根运行。模型、依赖与[离线回放](closed_loop.md)一致。提供空闲输出路径。演示不会打开摄像头或串口。

```powershell
$py = ".\.venv-strategy-gpu\Scripts\python.exe"
& $py -B -m rival_vision.live_probe tmp/live_observer.json --alternate-chess --phase-ms 50
& $py -B -m pytest -q -p no:cacheprovider rival_vision/test_live_shadow.py
```

[定时演示](live_probe.py)预先读入与离线测试相同的 14 对 320 × 192 合成场景，按各自的可用时刻投递图像和位姿。常规和金球各 2.7 秒，各缺失连续 4 组相机输入。图像处理和策略决策在独立线程运行，按本机时钟实测完成时刻。合成帧的间隔和内容固定，本机排队和推理时长会波动。

| 本机单核限额，轮换识棋，错峰 50 ms | 处理帧对 | 新图交付 | 其中有对手新定位 | 少执行的决策拍 | 曝光到本拍结束 P95 |
|---|---:|---:|---:|---:|---:|
| 常规 | 14 | 13 | 10 | 0 | 178 ms |
| 金球 | 14 | 13 | 10 | 0 | 162 ms |

[原逐拍记录](results/live_probe.json)中每局 18 个决策拍，另附停止标记。常规赛 3 拍相机超时、3 拍跟踪超时，金球 3 拍相机超时。上表延迟统计收到新图的拍次，起点取两张图中较早的曝光，终点取该拍结束时刻。旧记录无法完整还原策略首次读取时刻。定时演示包含在线线程唤醒与排队，图像已在内存中。离线回放则包括从磁盘解码和按时间戳重建排队。两项均未测 Pi 硬件和真实通信。

## 区分交付与策略使用

新记录带 `policy_trace_version=1`。视觉线程处理完毕时记 `ready_ns`，决策线程收到最新整组观测时记 `observation`。此时可能因缺少本车定位、未确认对手或控制超时而停止。下一拍若条件恢复且原始帧对还未满 300 ms，才可能实际读取它。收到新图的拍次由 `fresh`、`fixes` 和兼容字段 `first_use_ms` 汇总。

- `policy_use=null` 表示本拍未进入策略。`policy_use` 为对象时，`camera` 和 `fix` 分别记录本拍首次读入的帧对和对手定位。两项都为空时，策略仍运行，但没有读入新的视觉证据。
- 每项保留 `exposure_ns`、`ready_ns`、`delivered_ns`。帧对保留前后两次曝光，定位保留实际参与融合的最晚曝光。使用时刻取此行 `tick_ns`，离线回放取 `decision_ns`。
- `policy_usage.calls` 统计进入策略的总拍数，`cameras` 和 `fixes` 统计策略实际使用的新输入。`delayed` 统计交付以后另一个拍次才首次使用的次数。`late_calls` 是进入策略后耗时达到 150 ms 而仅记录停止的拍数。调用策略不能证明底盘已执行动作。

## 可选金球跟踪

在线观察时用 `LiveShadow(..., golden=True, timed_gold=True)`，或在合成定时演示命令中加 `--timed-gold`。默认关闭，常规赛不受影响。新模式保留较早一台相机单独看到对手时的原始曝光时间与卡尔曼速度。每个观测包仅从图像跟踪器产生，控制线程只收一个相机包。组内时差上限仍为 35 ms，接收时最早曝光年龄须小于 300 ms。[双摄时间对照](closed_loop.md#金球双摄时间对照)提供交错曝光复现命令及逐拍 `gold_clock` 字段说明。

一个观察器只供一个决策线程调用。适配器在每次调用期间把相机跟踪结果送入既有显式位置与速度接口，调用结束或抛错后恢复原策略对象。不要并发调用同一个策略实例或从其他线程读取内部状态。

## 接入实际采集

若要量化对手的位置和速度误差，先看[对手轨迹离线评估](shadow_eval.md)。每轮可传入唯一的 `run_id`。省略时使用本局阵营和开始时刻生成。Pi 记录保留本机开机标识摘要，确保第三方量测换算到同一开机的原始曝光时钟。参考轨迹仅在赛外离线打分使用。

1. 使用[原有采集和标定流程](../hardware_v3/field/README.md)取得同一安装状态下的前后相机内参、棋顶平面、光心位置。按[实拍输入](closed_loop.md)准备 lenses、plane 和 centers.json。在拍摄时保持设备 ID、图像尺寸、裁剪、焦距和光学组件一致。不能把演示标定用于实拍。
2. 下例在车载定位程序里调用。`capture_args` 沿用 [record.acquire](../hardware_v3/field/record.py) 的配置，须明确启用 pi，使用 front 和 rear 两路及空闲目录。定位线程独立运行，给观察器提供 `CLOCK_BOOTTIME` 的原始采样时刻、本车场地坐标毫米和顺时针航向角度。所有设备和定位须在同一台 Pi 上。下例中的 `subscribe_pose` 和 `unsubscribe_pose` 由实际定位程序提供，需接上底盘到货后确认的定位源。不要用模拟坐标或静态常量代替移动车的位姿。
3. 标定、对手与棋子模型、策略模型需先加载。采集预热后才开始本段计时。采集命令的帧数决定录像长度。使用此快捷方式时，归档和写盘也会占用相机所在设备的资源。测试时应记录实际相机频率与丢帧，并把固定节拍、轮换识棋和决策错峰分开比较。

```python
from pathlib import Path
import cv2
from hardware_v3.field import session
from rival_vision.closed_loop import VIEWS, models, read
from rival_vision.live_shadow import LiveShadow

def observe(capture_args, subscribe_pose, unsubscribe_pose):
    cv2.setNumThreads(1)
    lenses, planes = ({k: read(Path(d) / (k + ".json")) for k in VIEWS}
                      for d in ("lenses", "plane"))
    with models() as root:
        live = LiveShadow(lenses, planes, read(Path("centers.json")), root,
                          team="red", golden=False, alternate=False, phase_ms=0)
        token = subscribe_pose(live.pose)
        try:
            result = live.capture(capture_args)
        finally:
            unsubscribe_pose(token)
        session.write(capture_args.folder / "shadow.json", result)
```

- 定位回调为 `live.pose(sample_ns, x_mm, y_mm, yaw_cw_deg)`。预热前或结束后返回 False。相机原图在写盘抽样前交给 `live.image`，因此即使每 20 张留 1 张也能在线处理。此时离线回放只看得到保存成功的图像。需要逐帧复核时，应先验证连续存储能力。
- 若定位程序和相机已经在运行，可改用 `with live.workers():` 启动处理，在实际开局调用一次 `live.begin()`。给采集器 `on_frame=live.image`，独立发送本车定位。退出后读 `live.finish()`。不要同时调用 `capture`。每局只使用一个观察器，暂停时结束这段记录，恢复后的片段无法重建已过的比赛净时长。
- 每路最多保留三帧，挑选能用位姿夹住、曝光相差不超过 35 ms 的新帧对。跟踪前和在决策线程接收时检查最老图像年龄，达到 300 ms 就丢弃。未收到新位姿时不得外推。普通模式分别发布相机与跟踪，默认金球链路只用与整组最晚曝光同步的相机目标。策略每 150 ms 尝试一次，错过的拍不补发。单次策略耗时达到 150 ms 时仅记录停止。没有独立发车通道。
- `observation` 只给新处理结果，未带新图的拍读 `ages_s`。对手坐标、速度和标准差记录在 `fix`，缺测用空值。同步检查停机、曝光差、卡尔曼拒收原因、漏拍和重获目标所需时间。要计算位置误差必须额外用独立实测参照与对应曝光对齐，不能把定位次数当成精度。
- 若需离线核对底盘帧，在定位和实际反馈回调处另存 [MotionLog](motion_log.py)。在线和离线都保留原始曝光，不得拿磁盘写入时刻替换。
