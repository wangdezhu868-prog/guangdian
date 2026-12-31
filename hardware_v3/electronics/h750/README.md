# H750-DM 裸板打样与复核

[核对数据](audit.json) · 原始 UniBoard、衍生板工程、打样说明、BOM、Gerber 和制板图仅供项目内部使用，需从原设备经授权另行取得。

本机唯一打样目录是 `output/H750-DM/裸板打样/`。这是基于老师提供的 STM32H750VBT6 Car UniBoard V0.1.1alpha 与已有 SKYDIVE REPAIR 工程完成的项目内部修改，沿用原板尺寸与六层叠层。原始工程、带本机账户信息的工程归档和板厂文件留在本机。Git 中只留核对方法、对象差异、哈希与本地入口。

| 版本 | 原生全板 DRC | 成品铜层对照 |
|---|---:|---|
| 老师原版的本地临时副本 | 0 | 827 焊盘，2,771 过孔，铜边距最低 0.155 mm |
| REPAIR 的本地临时副本 | 9 | GND 3、+3.3V 4、VDDA_3V3 2 |
| H750-DM | 0 | 724 焊盘，2,485 过孔，铜边距最低 0.319 mm，未检出开路或异网短接 |

C84 和 C85 放到底层，C83/C84 补共用地孔，C85 独立近端地孔。U1.75 用 e935/e934 就近接内层 +3.3V，U1.74 补地线至 e13629，保留 U1.73 的 VCAP。板边退铜后由原生编辑器重铺。化学沉金、树脂塞孔加电镀盖帽、全板电测是本次询价建议。[嘉立创锣边说明](https://www.jlc.com/portal/server_guide_39801.html) · [嘉立创盘中孔设计](https://www.jlc.com/portal/q7i38630.html)

159 个位号和焊盘网络相对 REPAIR 不变。对比老师版，U7/U8 及原电机端口已经去除。PB8/PB9 接 U52 的 RXD/TXD，J1 引脚 1–4 是 GND、CANL、CANH、NC。U51.18/20 同网，不另分配。R60 只在总线端点装配。P1 仅接 12 V。四台外置驱动走独立 24 V 线束。R61 额定 1 A，不能让动力或 Orin 电流通过此地桥。USB2 的 VBUS 已隔离，未接自供电 USB 插拔检测。U5 温升、地桥电流、四机总线和比赛固件均需台架验证。

## 复核

在项目根目录执行。核对程序限定本次嘉立创专业版 3.2.149 导出的单板格式。安装环境实测使用 pyclipper 1.4.0、Shapely 2.2.0、NetworkX 3.4.2。保留原生输入，不要将较早的手工导出替换进来。

```powershell
python -B hardware_v3/electronics/h750/verify_release.py --evidence tmp/pcb-audit/fresh
Get-FileHash -Algorithm SHA256 'output/H750-DM/裸板打样/H750-DM-Gerber.zip'
```

- 老师版输入位于 `tmp/pcb-audit/H750-Teacher_backup/teacher-reference*.epro2` 和 `tmp/pcb-audit/teacher-comparison-only.zip`。REPAIR 原生输入位于 `tmp/pcb-audit/H750-Source_backup/before-routing*.epro2`。
- 成品输入取打样目录下的 `H750-DM_backup/H750-DM-Board*.epro2` 和 `H750-DM-Gerber.zip`。若有多个同名模式的归档，核对程序会停止。请明确本次对应的归档，避免按新旧时间猜测。
- 首次运行不带 `--reuse`。程序重新读取六层 Gerber 和钻孔数据，结合工程源、飞针数据重建物理分组，用两套几何运算核对成品，并同时检查图纸差异、关键回路、两面阻焊、关键锡膏中心和底面丝印。结果写入指定证据目录。只重做差异检查时可加 `--reuse`，先核对文件哈希。脚本不会修改原生工程或向外发送文件。
- [audit.json](audit.json) 中的 `teacher_delta` 为与老师版共用焊盘的变化，`repair_delta` 逐项记录相对 REPAIR 的对象变化，原生几何参数为 mil。路径见 `paths` 与 `local_links`，CAM 坐标单位为 mm。图中标注的是可复查的连续铜路径，未测阻抗、电流分布或电磁兼容。
- 本次采用 GitHub 上的 [EasyEDA 格式技能](https://github.com/easyeda/easyeda-format-skill) 处理本地交换文件，并参考 [JLCEDA PCB 检查流程](https://github.com/LuweiLiao/jlceda-skill/blob/main/skills/jlceda-pcb/SKILL.md)。本机旧客户端不使用面向新版的 [官方 CLI](https://github.com/easyeda/easyeda-cli-skill)。实际导入、重铺、原理图变更预览、ERC、DRC、备份与 Gerber 导出由本机原生客户端完成。
- 格式工具的结构与引用检查通过。完整新版 schema 对 REPAIR 和成品各给出 332 条相同的字段兼容提示，逐对象比较未新增，未将其记作全量格式验证通过。原生 ERC 仍有 1 组供应商属性警告和 7 条信息。供应商警告的 18 个位号在 BOM 表单独标记。C1 实例 N/A，装配前另外确认。

**交付 Gerber SHA-256**　`002081bfb6378383b4182d032fcf29afb3978a0b7fe504da2885622eeaa0658a`
