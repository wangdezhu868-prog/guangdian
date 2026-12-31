# Mini M294 反向横移复测

先拿已有 ID4 俯视录像的角点日志和真实发包日志做离线回放。若怀疑高位标记晃动，再印 [R01 双件盘](R01.3mf) 和 [A4 实尺标纸](output/pdf/R01_A4.pdf)，用低位双标复核同一曝光的车心和航向。仅供赛外，未接实车，没测得任何实车制动参数。底盘孔位仍待实测。

## 为什么测换向

[G19 存档复核](history.json) 的 35 次横移来自 11 个场景，不能当 35 局独立胜负。以新横移方向为正，切换瞬间真速度反向 34 次，上条指令反向 27 次，之前 150 ms 真位移反向 30 次，策略两帧观测反向 31 次。相对瞬时真速度分别有 7、4、5 次符号不同。两帧观测估速与瞬时速度绝对差中位 131.14、最大 278.76 mm/s。150、300、450、600 ms 车心仍落后起点分别 20、17、17、17 次，后两项包含后续决策。禁止用未来位移或瞬时真速度代替车上因果输入。

原 [制动试验](../brake_fit/README.md) 对单向到零有效。这里从原始记录另取换向窗口，接受前一段反向或斜移，后面可以继续变速，保留 [reversal.py](../brake_fit/reversal.py) 的符号口径。没有同起点对照就不能把回退距离解释为策略收益。

## 先跑无车回放

在项目根目录用 Python、NumPy、OpenCV ArUco，输出使用新路径。

```powershell
python -B -m unittest -v hardware_v3.reverse_fit.test_reverse
python -B -m hardware_v3.reverse_fit.dryrun --keep demo --out synthetic_copy.json
python -B -m hardware_v3.reverse_fit.replay demo/reverse/body.jsonl
python -B -m hardware_v3.reverse_fit.replay demo/reverse/body.jsonl --log demo/reverse/top.json --lens demo/reverse/lens.json --settings demo/reverse/settings.json --trial demo/reverse/trial.json --out reverse_out
python -B -m hardware_v3.brake_fit.reversal reverse_out/reversal.csv --axis=+y --gap 55
python -B -m hardware_v3.reverse_fit.history
```

最后一项需完整 G19 固定、噪声域存档。[合成回放](synthetic.json) 13 组含 5 组应拒绝项。示例换向后 300 ms 发包积分约 +114 mm，车心 −51.345 mm，右前角 −46.30 mm，左后角 −56.39 mm。240 ms 左后角越虚拟线 7.67 mm。单独将 ID4 偏移 2.5 mm 的样例被双标识别并拒绝。这些数值仅用于检验计算。

## 装配与排查

![R01 实尺图预览，仅从 PDF 打印](layout.png)

1. 对照 [单件 STEP](R01.step)、[STL](R01.stl)、[一对](R01_pair.step)、[含 D54 和 ID4 的总装](mounted.step) 及 [原 D01](../dummy/README.md)。原固定板 light 顶面高 140 mm。两件相同，单件 40×139×2.4 mm，PETG 平放，0.4 喷嘴、0.2 层高、4 道壁、上下各 4 层，220 方盘。实心两件共约 16.13 g，按 80 元/kg 约 1.29 元，另计螺钉、标签。打印后检查平整、孔距，含螺钉重称。
2. 机械系前 +X 左 +Y。前右件复用顶板 (140.5,−8)、(136,−136) 两孔，另一件绕竖轴转 180° 用相反坐标。试配 4 颗 M3×10，头径 ≤6.8，顶板 1.5 加件厚 2.4 后理论余长 6.1 mm。量有效螺纹和底部净空再选长度。不得强拧、扩孔。外沿 x=±146.5，仅内缩 0.5，超声预留最小间隙也仅 0.5 mm。若碰探头、线束、活动板、遮急停或镜头、越过板面或支架松动，拆下两件，单用原 ID4 重录。
3. PDF 横向 A4 原尺寸打印，分别量横竖 100 mm，黑边 30、裁边 40 mm。先转支座再贴纸，两箭头都朝车头。ID7 中心 (126.5,−103)，ID8 (−126.5,103)，标称基线 326.26 mm，纸胶合计 0.2 时 z=142.6。实测每标黑边、中心三坐标。配置用**前、右**，名义偏置分别为 [126.5,103] 和 [−126.5,−103]。保留原 ID4 高位标，沿用 [地标 0/1/2/3/5](../stop/markers_A4.svg)，移走 ID6 及多余标记。
4. [CAD 检查](inspection.json) 含 444 对名义无体积干涉、12 层闭合切片。[排盘](plate.json) 已回读。仅考虑已建模障碍且镜头高 2400 时，两轴相对车心偏移均小于约 179 mm 才有双标黑边外各 2 mm 的保守无遮挡范围，整片白边可能被超声遮住。焦距 1700 px 时黑边约 22.6 px，接近原 22 px 门槛。断动力手推覆盖整条路径验证，注意边缘与运动模糊，失败就重布相机、重标定，勿调低拒判门槛。

## 实测记录

沿用 [stop 同步、校准与 Recorder](../stop/README.md)，只取空场 open_brake、固定推板、无假车。先断电手推校核，独立具备实车试车条件才使用已有发包记录。没有控制器发送成功回调的录像不能测指令响应。本目录无驱动控制。先对左右分别记录静止起步、同向变速、反向换向和斜移后换向，留存载荷、电量、垫面和实际时序，按速度和方向分开比较；不要直接把仿真速度当试车值。

原顶摄仅保留 ID4 时用旧日志。双标需使用 [capture.py](capture.py) 保留 7/8，Pi 端 Picamera2 仅记录角点，以下参数仅示例，ROI、曝光、镜头和帧率按实机标定。两设备依 stop 的光脉冲校时，只有同一 boot 才可共用 CLOCK_BOOTTIME。

```bash
python -B -m hardware_v3.reverse_fit.capture --pi --isolated-overhead --lens top_K.json --out top.json --run-id RUN --seconds 20 --fps 60 --gain 2 --exposure-us 800 --light-roi 120 340 18 18
```

- 将 [trial.template.json](trial.template.json) 另存，每次事件一份。与设置、日志对齐 setup_id、run_id、source。先只传 body.jsonl 列候选，按实验记录取真实切换到纯横移的首包 event_sent_ns，非决策时刻或心跳。确保 −150 至 +600 ms 内有效观测和发包均覆盖。候选列表不识别策略名称。
- 世界 +x 右、+y 下，axis 填 +x、−x、+y、−y 之一，负号用 ASCII。车头向右时左移是 -y。bounds_world_mm 填虚拟矩形 [xmin,ymin,xmax,ymax]；edge_fit_error_mm 量取板缘、外形及配准误差。两项确认只在已核实时勾选。若无独立证据约束车心及所有角点的最大线速，independent_max_edge_speed_mm_s 留 null。
- 单标 witness 留 null。双标将 [witness.template.json](witness.template.json) 对象填入 witness，按静态独立复测填投影边长、基线、中心及角度误差限。各自按实测高度求交，用 7→8 基线和中心偏置还原车体，比对同曝光 ID4。两路共享顶摄与地标，无法排除共同标定偏差。双标失败不降级。用上面 replay 完整命令替换五项输入，保留原件与输出哈希。

## 读 report.json

看 command 的前包、前 150 ms 投影均速、决策至发送耗时与下一次变更。horizons 给 150/300/600 ms 插值车心和四个物理角点位移，front_edge 与 rear_edge 是沿指令轴最前、最后的支撑边。center_response 记录采样最远回退和回升，包含传动、惯性和采样影响，不能拆出 MCU 延迟。legacy_reversal 的负值仅为点估计。若独立速度上界为 B，方向比较留出两端各自空间误差加 B 乘时钟误差与半帧最大间隔之和，缺 B 时拒判方向置信。boundary 标出最差角点、边及采样余量，负值表示越过虚拟线；连续余量是条件下界，不作碰撞、犯规或安全放行依据。

重建依次运行 `python -B -m hardware_v3.reverse_fit.build` 与 `python -B -m hardware_v3.reverse_fit.printout` 后接 `sheet`、`pack`、`verify` 各一次。CAD 用 CadQuery、Trimesh、manifold3d，排盘用 lib3mf，标纸用 ReportLab、pypdf、Poppler pdftoppm，角点沿用 [OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) DICT_4X4_50。重建会覆盖本目录生成件，建议先复制。
