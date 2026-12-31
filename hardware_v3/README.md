# Mini 麦轮推棋车 · 加工与联调入口

**贴板盲区试验**　[两版新前桥和 STL](near/README.md) · [D54 前双摄标定和回放](field/D54.md) · [相机时序、内参与保护玻璃检验](field/README.md)。D54 兼顾远端对手和前板棋面，三路相机能否同开仍要验证。不要仅凭几何可见面积认定棋种可识别。

**底盘到货前**　先看[桌面标定台与六种打印件](bench/README.md)、[对手投影与跟踪](rival/README.md)、[双摄识别与实拍采集](../rival_vision/README.md)。孔位先留空，标定台只复用上层相机桥的孔。

以厂家 Mini 麦轮版轮廓为设计基准。**车底四个安装孔保留到实测后再开**。当前为虚拟装配、配合与算法台架包，整车尚未实测，不能据此认定通过检录。纸面几何约 294 × 294 × 253 mm，车外硬件、紧固件、线缆和所有运动状态均须纳入复核。按本次附件，整车质量必须严格小于 2,500 g。

![轻量双摄参考装配](mechanical/light/views/layout.png)

## 先做三件事

1. 先打印[孔配合试片](mechanical/light/stl/00_fit_coupon.stl)，决定沉孔、嵌件和孔补偿。按[底盘实测表](mechanical/measurement.csv)核对实物，不直接采用 URDF 孔距。四面推板离地目标 3 mm，连续推面覆盖 17 mm 棋子侧面。轮子保持原高度，传感器板抬高到 140 mm。禁止车底收棋、闭合夹棋或用板压在棋上。
2. 结合[采购表](electronics/BOM.csv)与现有上位机选一枚广角相机做实拍标定。评估近端漏检、整带遮挡、远端字形和运动模糊后再决定双摄或四摄。先核对电源与质量，避免重复购置主机。四摄使用不同的顶板和副机转接件，不能直接在双摄顶板上加两个支架。
3. 先台架断电验线路，再进行受保护供电、物理急停和串口断流测试，任何一项没通过均不落地。参考[外设与接线](electronics/README.md)和[验收字段](electronics/measured.example.json)。控制算法每 150 ms 更新，底盘心跳单独 25 Hz，不能把旧指令伪装成新指令。此包没有自动发车或写串口入口。

## 文件导航

- [机械设计、物料和装配](mechanical/README.md) · [轻量版 STEP](mechanical/light/mounted.step) · [可打印件](mechanical/light/stl/) · [顶板切割图](mechanical/light/cut/deck_cut_mm.dxf) · [四摄 STEP](mechanical/quad/mounted.step)。
- [四视角标定模板](electronics/rig_targets.csv)和[去畸变后标定工具](electronics/calibrate_rig.py)。算法按各自曝光位姿映射到场地毫米，35 ms 内跨视角去重，按真实视野并集处理漏检。对手追踪需要可靠的中心坐标；四路超声为定位候选，不直接当作对手坐标。
- 轻量主结构实心材料估算 503.44 g，另加七件外设支架约 82.58 g。剩余不足 1,914 g 的预算给底盘、电池、计算、相机、开关、线束、紧固件和全部附属设备。量不到原车重量前不要批量下单。四摄另计副机、电源与支架。
- 打包后的根目录有车端模型、接口和示例。安装 requirements.txt 后，在解压根目录运行 `python -m hardware_v3.verify_stack`，用合成反馈和示例观测交叉验证两阵营、两阶段、合流、运动帧及失效停车。该程序不连接串口，也不能证明硬件能实际刹停。训练环境和用户原始厂家资料不包含在便携包内。
