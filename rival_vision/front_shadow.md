# 前摄补帧接入双摄影子模式

[FrontShadow](front_shadow.py) 是可选观察器，沿用 [LiveShadow](live_shadow.md) 的主双摄、策略与记录。两次独立曝光才能确认对手。补帧只更新内部跟踪器，不能单独发布定位、识棋、替换主观测或发车。每局新建实例。

## 选择一种接入方式

先准备实测的前后摄内参、棋顶平面和光心，定位与图像统一使用同机 `CLOCK_BOOTTIME` 纳秒。原图为标定尺寸的 BGR，事件与设备配置沿用 [record.collect](../hardware_v3/field/record.py)。`live.pose(sample_ns, x_mm, y_mm, yaw_cw_deg)` 接收本车场地坐标和顺时针角度。缺少能夹住曝光的位姿时会等待，插值间隔上限 100 ms。

**已有采集程序能识别中间帧，或两路相位不稳定时，显式分流。** 前摄按曝光顺序逐张送入，主对的前、后帧各调一次 `live.image(event, profile, bgr)`。额外前帧只调 `live.front(event, profile, bgr)`。同一曝光不能走两条路径。由外部程序启动已预热的采集和定位，停止并回收回调后退出 `workers()`。

```python
from rival_vision.front_shadow import FrontShadow

live = FrontShadow(lenses, planes, centers, models_root,
                   team="red", golden=True, timed_gold=True)
with live.workers():
    live.begin()
    # 由已有采集程序调用这三个回调，持续到本轮采集结束
    run_acquisition(on_pair_frame=live.image, on_extra_front=live.front, on_pose=live.pose)
result = live.finish()
```

`run_acquisition` 由采集方提供。后台线程已负责 `process()` 和 `poll()`，不要再启动第二个视觉生产者。

**两路稳定同步在 20 Hz，且已测得主对曝光相位时，可自动分流。** 沿用 [树莓派接入示例](live_shadow.md) 的定位订阅及 `result = live.capture(capture_args)`，只将构造器换为 `FrontShadow(..., pair_offset_ms=50)`。此例假定主对曝光在 `begin()` 后 50、200、350 ms 等时刻。每 150 ms 主窗口前后各 20 ms，两路曝光差仍须不超过 35 ms。窗外前帧自动进入补帧槽，窗外后帧跳过。参数只决定分流，不同步相机。`phase_ms` 只设置决策错峰。实测相位漂移或主对减少时改用显式分流。

## 现场检查

在相同主帧、模型和位置条件下，对比只送主对与额外送前帧两组。以下代码在采集结束后读取结果。

```python
from collections import Counter
from hardware_v3.field.session import quant

events = result["front_shadow"]["events"]
print(Counter(e["outcome"] for e in events))
for field in ("queued_ns", "begin_ns", "detected_ns", "done_ns"):
    print(field, quant([(e[field]-e["sensor_ns"])/1e6 for e in events if field in e]))
print(result["counters"], result["policy_usage"])
```

- 每列为曝光到该阶段的毫秒数。逐条检查 `pose_lo_ns ≤ sensor_ns ≤ pose_hi_ns ≤ latest_pose_ns ≤ begin_ns`。检测完成后记 `detected_ns`，进入跟踪器前记 `update_ns`，最后记 `done_ns`。`state.last_ns` 相对本局开始，其余上述时间为绝对纳秒。
- `superseded` 表示单槽丢旧，`pair_priority` 表示主对先到，`main_arrived` 表示处理中有主帧到达，放弃本次更新。已开始的 ONNX 调用无法中断。关注 `waited_for_pose`、`waited_for_pair` 和 `expired`，默认帧龄达到 300 ms 即过期。即便内部已有 `internal_fix`，仍须核对主对的 `rows[].policy_use.fix`。
- 同看 `counters.processed`、`skipped_ticks`、`expired_mail`，以及 `policy_usage` 的 `fixes`、`late_calls`、`stages_ms.exposure_to_done.p95`。缺计数按零处理，空分位数表示无样本。若策略实际读取的新定位没有增加，或主帧超时明显增多，保留原双摄。

[七项测试](test_front_shadow.py) 使用合成像素、真实 ONNX 和可控时钟，覆盖双次确认、补帧不发布、主对优先与迟到回滚。它们没有测量 Pi 帧率、实景遮挡或定位精度。现场需要用[同钟独立参考轨迹](shadow_eval.md)另查误差与重获。项目根目录离线复核命令如下。

```powershell
python -B -m pytest -q -p no:cacheprovider rival_vision/test_front_shadow.py
```
