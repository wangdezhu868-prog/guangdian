# Mini M294 + D54 装车称重

## 前 A 半面首样打印盘

[下载六件 3MF](front_A.3mf) · [网格与摆放检查](plate.json) · [装配说明](../tactile/README.md) · [光门与采集板](../touch_io/README.md)

假定热床为 220 × 220 mm，T01、T03a、T04、T05 各一件和 T06_30 两件。六个独立实体保留 STL 的打印朝向，XY 最小间距 8 mm，距边至少 10 mm。实心 PETG 按 1.27 g/cm³ 估算 164.63 g，支撑、裙边和填充会改变实际耗材。本盘只做试架。T04、T05、T06 都不计入整车。

这是几何文件，未绑定打印机和耗材。切片时保留六件原比例和朝向，复核支撑、薄挡片、喷嘴和夹具避让。若床面不够，按装配说明改用单件 STL。没有实际打印和通电。重建需 NumPy 与 lib3mf 2.5.0，执行 `python hardware_v3/tactile_fit/plate.py`，程序从六件 STL 重建并严格回读 3MF。

## 装车核算

**还没有整车实测值。** 先复制 [称重.csv](称重.csv)，只填副本。想直接看是否低于限重，可仅填末尾对应的整车行。分项用于装车前权衡与核对。工具只读输入并输出到终端，不改装配、硬件检查表或已有打包文件。

## 现有设计已经计了多少

按[第一轮通知第 5 页](<../../第十五届全国大学生光电设计大赛通知（第一轮）7709066092906025232.pdf#page=5>)，整车质量**严格低于 2500 g**。表中小数用于核查加减关系，不表示称量精度。

|配置|已计主要部件|已计估算 g|其余实装合计须小于 g|
|---|---|---:|---:|
|fixed|M294 原固定板和 D54|611.412|1888.588|
|touch|换八块独立活动下板和八路采集结构|729.659|1770.341|
|std|touch 加标准窗夹支架和雷达托板|806.882|1693.118|
|low|touch 加低版窗夹支架和雷达托板|803.326|1696.674|

- [轻量结构](../mechanical/light/inspection.json) 358.74 g 打印件 + 144.70 g G10 + [D54 相对原桥增量](../near/inspection.json) 25.392 g + [七件外设打印架](../electronics/parts/checks.json) 82.58 g = 611.412 g。七件包括四个超声架、急停架和封闭盒两件，别再加一次。后摄支架已在结构内，所有实际装车的相机板、排线和额外采集设备仍要称，包含关闭但未拆掉的后摄。
- [触板替换](../tactile/inspection.json)减原八板 158.442，加上下板打印件 231.407、弹片 3.736、[头板与载板基材及两层绝缘板](../touch_io/cad/geometry.json) 41.546 g，净增 118.247 g。采集 Pico 和超声 Pico 是两块实物。裸板估算不含已焊器件、焊料、线束和紧固件。
- [标准](../tactile/alternate/fit.json)或[低版](../tactile/alternate/low/fit.json)只加一套支柱与夹片及一块 T08。替掉的四根 5 mm 柱原本就不在 CAD 质量内。两方案都未计雷达本体及安装、转接供电等。低版只省 3.556 g，下面余量缩到 1.4 mm，选择应结合[扫描面与间隙](../tactile/alternate/README.md)。
- 缺失件按输出的 missing 和表中 notes 逐项查。实装 Mini、电池和动力保护等均未预填。T04 靠模、T05 试架、T06 斜座、台架电源和临时标记不上车不计。绑带、遮光条、额外压重、随车线头等全部计入。任何未填分项都不会自动视作零质量或实测合格。

## 实秤操作

1. 记录秤的量程、检定或校核依据及本次配置。空秤回零，水平摆放，无外部线缆拉扯或物体支撑，含电池、附件与最终紧固件。重复放置，保守记录最大稳定读数。error_g 填实际可依据的绝对误差上界，涵盖分度、零漂等。若未知就留空，不用显示分度冒充精度。
2. 用 UTF-8 CSV 保留英文表头。mass_g 和 error_g 只填正数，单位克。每个填写行 source 填 measured，模拟数据单独文件填 synthetic。整车行 covers 以 @ 开头，all_onboard 填 yes 表示所有实装件齐全，否则填 no。分项行这一列留空。不同底盘或不同实装批次单独建表。
3. 单个部件或小总成优先实测替换 CAD。若焊好后合称八头板、主载板、采集 Pico、器件和上下 G10，把一行 covers 改为 `laminate+touch_elec`，另一个原始行的数值及来源留空。若把线、胶和固定件也一起称，再加 `+touch_fix`。同一部件重复登记、互斥件混称会报错。不同版本无法拆分的已称总成会标 nontransferable_groups，该版本回到可用 CAD 与缺项。不要把整车读数填到分项中。
4. 项目根目录运行。第二条命令用副本制表后的真实文件路径。

```powershell
python hardware_v3/tactile_fit/weigh.py
python hardware_v3/tactile_fit/weigh.py .\车一.csv --json
python hardware_v3/tactile_fit/test_weigh.py -v
```

只有完整实称、读数加误差仍小于 2500 且没有明显分项矛盾，才显示 BELOW_WITH_MARGIN。AT_OR_OVER_LIMIT 表示读数本身达到或超过限制，MARGIN_UNCERTAIN 表示误差上端触线，ERROR_UNKNOWN 表示误差未知，RECHECK_DISCREPANCY 提醒检查分项与整车是否同一配置。分项合计不会再叠到全车读数上。多条整车记录给出版本差值，只有其它装备相同才可归因于改件。

带触板无雷达的 @touch 实称通过上述筛查后，radar_planning_only 给出可留给雷达本体、供电、线和安装件的严格上限。取 2500 减全装称量上端，再减支架托板实测上端或 CAD 估算。只有单独称 post5 并填误差时才加回旧底柱的保守下界。若结果为负，当前预算已经不足。改装后仍要重新称整车。

## 对接原整车检查

把相同的整车读数填进现有 [measured 表副本](../electronics/measured.example.json) 的 mass_g，其他检验项按真实结果填写。以下命令在内存调用 [check_hardware.inspect](../electronics/check_hardware.py)，不运行其写文件入口。要求所选配置通过质量筛查且两表原始读数一致，最终仍需看电子检查项及现场检录。

```powershell
python hardware_v3/tactile_fit/weigh.py .\车一.csv --hardware .\硬件实测.json --profile touch
```

基本核算只用 Python 标准库。联查和 8 项专项测试需项目已有 NumPy。无需串口、电子秤连接或 GPU。
