# Mini 麦轮版到货与加工交接

**四个底盘孔仍待实测。** 这里把已有表格放进同一批次目录，校验时只读副本。先做孔配合与整车称重，待实车测量后复核 CAD。此工具不控制设备、不生成加工图。

## 入口

在 `E:\guangdian` 运行。将 `mini01` 换成本车本次装配编号，首条命令只执行一次。重装、换底盘或改变载荷后另建批次。

```powershell
python -B -m hardware_v3.mini_intake.intake init .\mini01
python -B -m hardware_v3.mini_intake.intake check .\mini01
```

|阶段|做什么|打开哪些文件|
|---|---|---|
|未到货|打印孔配合试片，实测嵌件、沉头及下缘塞规。D54 试装可在桌面完成。|[00 试片 STL](../mechanical/light/stl/00_fit_coupon.stl) · [D54 前桥 STL](../near/stl/D54.stl) · [定位夹](../near/stl/D54_keeper.stl) · [台架三盘](../near_touch_print/README.md)|
|到货断电|轮轴矩形中心投影为原点，X 前、Y 左、Z 上。记录满载四点高度、扫掠包络、四孔和对角复测。|填批次的 `session.json` 与 `measurement.csv`，看[逐项格式](填写与复核.md)|
|加工复核|看“机械送审资料齐备”和逐孔净距。重新核对承力、加强舌、螺母、线束与轮子后再讨论开孔。|[原板实尺图](../mechanical/light/cut/deck_1_to_1.svg) · [无底盘孔 DXF](../mechanical/light/cut/deck_cut_mm.dxf) · [D54 整体 STEP](../near/D54_mounted.step) · [改参数步骤](../mechanical/README.md)|
|装完静检|填 `称重.csv` 的对应整车行及 `measurement.csv` 的整车尺寸、12 点底隙。不把零件再加到整车读数上。|[称重口径](../tactile_fit/README.md) · [触板半面试印](../tactile_fit/front_A.3mf) · [触板与雷达兼容范围](../tactile/alternate/README.md)|
|上电前后分开核对|先断电核线、保护和固定。由有条件的人员做受控电气测试，依次补齐 `electronics.json`。两颗前摄按实装重新标定。|[电气和 BOM](../electronics/README.md) · [D54 同机标定](../field/D54.md) · [双摄原测点](../field/stock_d54.csv)|
|独立实测|推棋和停车试验分开。照原流程先手推、后空跑道，记录停稳距离。|[近摄与光门](../near_touch/README.md) · [棋子滑行](../coast/README.md) · [制动距离](../stop/README.md)|

**判读**　空表或缺项会返回 1，资料格式错误或读取失败为 2。返回 0 仅说明列出的检查未见缺项。加工和发车仍需独立确认。原量测表、质量工具和电子工具保持原样。[校验源码](intake.py) · [扩展字段空表](session.template.json) · [专项测试](test_intake.py) · [比赛约束与机械依据](../mechanical/README.md)
