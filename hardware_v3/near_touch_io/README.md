# 无车同台试验 · D54 近摄与前半面光门

本包只记录和离线诊断。没有实拍、实车成绩或可驱动的控制接口。独立光门只测半板形变。单头能否触发、是否恰好由一枚棋触发、颜色或棋种是否可辨，是三个分别评价的问题。**贴板时尤其不要直接用近摄棋种加减分**。本轮同一组 42 张合成接触图中，现标定识对颜色 38 张，连棋种一起对的只有 14 张。

## 没有实物也能复核

从项目根目录执行。使用原有 OpenCV、NumPy、SciPy、ONNX Runtime CPU 和 pytest 环境。输出请给新文件名。前两条分别生成原始帧/光门/标签示例及重新解码的结果。

```bash
python -m hardware_v3.near_touch_io.dryrun --out synthetic_trial.json --keep examples_trial
python -m hardware_v3.near_touch_io.replay examples_trial/clear/session.json --static-pose 350 500 0 --out check_trial.json
python -m hardware_v3.near_touch_io.audit examples_trial/clear/session.json check_trial.json --labels examples_trial/clear/labels.csv --out audit_trial.json
python -m hardware_v3.near_touch_io.pixels --out pixels_trial.json
python -m hardware_v3.near_touch_io.crop_probe --out roi_trial.json
python -m hardware_v3.near_touch_io.crop_probe --pinhole-only --out pure_trial.json
python -m pytest -q hardware_v3/near_touch_io
```

### 原图固定，只改近端取样区

[带遮挡的 42 片逐例配对](crop_cad.json)用同一批 960×540 原图、同一份 CPU YOLO11n，14 类各 3 个位置与转角组合。固定棋心前向 180.5 mm，横向依次 +72、+25、+120 mm，转角 0°、93°、208°。每个位置只配一种角度，无法分离角度、位置两项影响。棋顶 z=17。先按原版 light D54 和超声的 [CAD 投影](shadow_profile.json)遮住光线受阻处，再重建不同取样区。唯一框中心须在真值 30 mm 内，分数至少 0.60。偏差按唯一框统计。文件保留全部逐例预测、网络及输入摘要。

|近端 x mm|最小 CAD 余量 mm|图边余量 px|颜色对 / 42|颜色及种类对 / 42|中心 x 偏差中位 mm|
|---|---:|---:|---:|---:|---:|
|165 原域|12.39|43.98|38|14|+9.1|
|160 模拟|7.39|33.43|39|19|+6.5|
|155 模拟|2.39|21.15|41|21|+4.1|
|147 模拟|−5.61|0.69|42|20|+1.2|

155 相对 165 救回 8、丢掉 1 个全类判断。147 的理想针孔极限约 146.74 mm，机械遮挡到 152.61 mm，忽略遮挡会把 147 的偏差算成仅 +0.1 mm，见[针孔对照](crop_probe.json)。轮廓用 [shadow_profile.py](shadow_profile.py) 从近摄组原网格生成，按每条 y 取 147 到 165 之间最远遮挡点，含保守填充。可在原近摄 CAD Python 环境重跑。未纳入新增半板、真实支架误差、广角畸变、光照及滚快门。**实采仍严格使用 165 域**。优先另制小标试 160，实际测光学和运动余量、重做 z=17 平面和独立留验后再讨论替换。未导出任何放宽标定。

[像素压力试验](pixel_stress.json)共 210 次真实 CPU ONNX 推理，素材是项目自带字形，不能代表实拍泛化。为隔离裁切对识别的影响，连续两帧复用同一检测结果。到板前 x=245 时全类对 20/42，贴板降到 14/42，独立像素噪声标准差 16 时为 10/42。横条覆盖外径 25% 时，加颜色否决前后正确/错色/拒判从 35/1/6 变 35/0/7，遮 50% 时从 14/2/26 变 3/0/39。后者漏掉绝大多数，无法称为可靠抗遮挡。

### 时序和丢帧

[合成事件报告](synthetic.json)由 21 种定向场景、8 组各 100 个种子的轨迹和原始串口帧构成。这部分直接生成检测候选，不跑图像网络。等价的干净样例重复不产生新的独立证据。每格为正确颜色 / 错色 / 拒判，真值是一枚靠近 A 半板的红棋。延迟为首行曝光至候选可用，默认 45 ms，20 fps。触发后 150 ms 的列仅允许等待已经曝光的图像。

|模拟条件|边沿刚可用|采样后 150 ms|
|---|---:|---:|
|干净|100/0/0|100/0/0|
|位置标准差 5 mm|94/0/6|94/0/6|
|位置标准差 10 mm|70/0/30|70/0/30|
|独立丢帧 25%|73/0/27|73/0/27|
|独立丢帧 50%|41/0/59|41/0/59|
|每帧 20% 反色|64/4/32|64/4/32|
|延迟 90 ms|0/0/100|100/0/0|
|6 mm、丢 25%、反色 10%、延迟 105 ms|0/0/100|52/1/47|

同半面两枚可见时拒判，另一枚持续漏检直到旧轨迹退出时仍发生一次误归属，见 unseen_pair。弱接触和丢同步可完全漏掉按下。断线、无光、CRC、USB 晚到注入在首次按压之后，不能据首次成功就说全段可靠。需另查逐包故障和恢复、独立按下次数、空压和释放。这里没有估算牛顿值。

## 到件后的同场采集

1. 用[手推台架](../near_touch/README.md)和[光门电气原图及独立触点](../touch_io/README.md)。只在电机电源物理隔离、手滑或静态状态做。机械坐标前 +X、左 +Y，前 A 为 CH1、中心 y=+72，前 B 为 CH0、y=−72。单头先做 A。导电箔与板卡绝缘，用原有独立参考回路测接触，GPIO 全部输入，禁止把箔直接搭到相机板。复核实际 gpiochip、线路偏移和 Pico 设备，下面的设备号、时间、焦点、曝光和 ROI 都是示例。
2. 按 [D54 实拍流程](../field/D54.md) 生成 near 的镜头文件及平面文件，固定保护片、焦点、分辨率和裁切。查实际滚快门读出上界，不能把 25 ms 直接当实测值。按原光门脚本提示水平做空闲、手动行程、释放，禁止用斜座 stationary 日志。装 B 时另采 channel 0，两个文件一起交给 heads，须同板同装配。Pi 依赖 Picamera2、libcamera 及 gpiod v2。

```bash
python -m hardware_v3.touch_io.capture single --channel 1 --pi --motor-power-isolated --setup protoA --device /dev/ttyACM1 --chip /dev/gpiochip0 --sync-line 17 --out A.json
python -m hardware_v3.near_touch_io.heads A.json --out heads.json
python -m hardware_v3.near_touch_io.capture bench1 --pi --motor-power-isolated --setup protoA --run-id N01 --fixture sliding --heads heads.json --device /dev/ttyACM1 --chip /dev/gpiochip0 --sync-line 17 --foil-line 27 --reference-channel 1 --lens lenses/near.json --plane plane/near.json --camera 1 --fps 20 --seconds 12 --padding 5 --gain 2 --exposure-us 1000 --readout-bound-ms 25 --light-roi 1400 432 20 20 --save-every 5
python -m hardware_v3.near_touch_io.replay bench1/session.json --out report.json --template labels.csv
```

3. PREPARE 到 BEGIN 及 END 后卸载，仅中段手动推动。记录前后各 5 秒供时钟拟合。滑程 0…420 mm，棋心相对起点 x=480.5，约到 300 mm 开始推。分别试 25、72、120、145 mm，双棋同排 y=30 和 110，前后排 x=480.5 和 555，空压与无棋，装齐 A/B 后加接缝。不要强压止挡。无独立箔参考时同时去掉 foil-line、reference-channel，不能把光门自身当真值。无同步灯则去掉 light-roi。异钟俯拍时按照滑台说明让两台相机都看到同一漫射灯，核实**原图** ROI 全程不出框并且不干扰棋面。保存 PNG 会引入额外帧间间隙，检查 camera_seq_gaps 和延迟分位。
4. labels.csv 按独立录像核对每个参考下降沿，在 expected 填 red、white、ambiguous、non_piece 或 unlabelled。未决要显式填，不猜。额外人工同步真值填 annotation_basis=manual_sync，保留 source、run_id、channel、reference_ns。单通道每个参考后 180 ms 内须正好一个可用按下，重叠区间和触点抖动会拒收。无覆盖的按下记 unmatched_presses，不能直接算误报。可再用 ID6 离线换算滑台位置。伪造固定姿态会被拒绝。

```bash
python -m hardware_v3.near_touch_io.audit bench1/session.json report.json --labels labels.csv --out verdict.json
python -m hardware_v3.near_touch.pose --session bench1/session.json --overhead overhead.json --lens top_lens.json --settings settings.json --out pose.csv
python -m hardware_v3.near_touch_io.audit bench1/session.json report.json --pose pose.csv --out world_audit.json
```

pose.csv 与台架组共用 sample_ns、ready_ns、x_mm、y_mm、yaw_cw_deg、uncertainty_ms、run_id、source。只按原曝光时刻在 55 ms 以内两侧真值插值，位置时钟不确定度超过 40 ms 则拒收。这里给出相机检测点在参考台架位姿下的位置，未独立测量棋心。俯拍资料仅用于实验后核验。

## 接口边界

- [采集](capture.py)双线程保存同 Pi CLOCK_BOOTTIME 纳秒，帧保留 SensorTimestamp、received_ns、copied_ns、ready_ns，光门保留原串口行、同步边沿、接收和解析可用时刻。首行时间约定沿用 [libcamera](https://github.com/raspberrypi/libcamera/blob/main/src/libcamera/control_ids_core.yaml)。[回放](replay.py)只在 ready_ns 后消费，视觉的保守曝光结束须早于按下采样至少 2 ms，首行距边沿最多 100 ms。单头沿用原有电气检查和滞回逻辑，先看到卸载才认可变化。电气故障锁存，丢同步后须重新建立基线。故障后查看 optical_samples，排查后重做。
- [局部关联](association.py)借鉴 [SORT](https://arxiv.org/abs/1602.00763) 的预测和分配，使用 [SciPy 最小权匹配](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) 和两帧位移。匹配用位置，颜色独立核验。最多短推 80 ms，不改变原时间戳。保留多候选和刚失踪竞争者，接缝或角落 10 mm 内、色变、置信度低于 .60、颜色掩膜缺证据均拒判。返回速度为车体系相对速度 mm/s。只有两帧棋种一致才返回候选分值，这依然不足以证明得分。
- [G10 示例](g10_example.json) 取 two_halves 合成静态第七个节拍。静态实采须用 fixture static，回放加 --static-pose 350 500 0，换成现场测出的车心毫米和顺时针度数。世界 +Y 向下，航向 0 时机械左为世界 −Y。轨迹 32×6 依次为世界 x、y、红 0 白 1、棋值、曝光龄秒、置信度。未知行龄 −1、置信度 0。滑台日志无静态轨迹输出。
- 每 150 ms 读一次，光门延迟至少 100 ms，含同步裕量不超过 180 ms。只有两个前半面都有效才 OR。field_pads 顺序 +X、+Y、−X、−Y，未装方向恒 null。单独脉冲可能错过采样窗，故保留独立事件流。masks_complete 和 motion_authorized 恒 false，禁止补零后直接控制。G10 的实战胜率仍需另做完整传感器和真实闭环验证。
