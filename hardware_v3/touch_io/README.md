# Mini 294 四面接触采集

建议先打样 **一块前 A 半板、一块光门小板、一块采集板**。第一关是验证最轻的棋子在中间、角部和接缝处能否让光门可靠变化，同时急停和横移不会产生同样信号。对照 [挡板机构](../tactile/) 与 [BOM](BOM.csv)。未接真实硬件，未下单，未发电机命令。

这里测量的是半板朝内退让引起的光量变化。墙、对车、棋子、手和急加速都可能产生响应。**接触不能判断棋子身份、数量、颜色或推进成功。未触发也不能证明已经分离。** 先作旁路诊断，四面任一失效取消本轮接触特征，沿用未接触传感器时的视觉和原策略。禁止替代急停、接触保护或裁判判定。

## 先在电脑复现

项目根目录 Python 3.10+，回放本身只依赖标准库，单测需 pytest。输出路径均为新的文件或目录。

```powershell
python -B -m pytest -q -p no:cacheprovider hardware_v3/touch_io
python -B -m hardware_v3.touch_io.dryrun --keep touch_demo --out touch_summary.json
python -B -m hardware_v3.touch_io.calibrate single touch_demo/single.json --out one.json
python -B -m hardware_v3.touch_io.calibrate fit touch_demo/fit.json --out bench.json
python -B -m hardware_v3.touch_io.calibrate finish touch_demo/L0.json touch_demo/L1.json touch_demo/L2.json touch_demo/L3.json touch_demo/L4.json touch_demo/L5.json touch_demo/L6.json touch_demo/L7.json --bench bench.json --out timed.json
python -B -m hardware_v3.touch_io.capture replay --input touch_demo/observe.json --profile timed.json --out observed.json
```

[合成压力报告](synthetic.json)从 12 位 ADC 注入值开始，经过与固件相同的封包、计时回绕、CRC、双脉冲对时、阈值标定和两帧确认。正常段 630 包，622 个完整四面向量符合注入状态，8 个处于边沿确认期而标记未知。人为注入参考触点到光变化延迟 4–11 ms，八路各 6 次，最慢的触点到接收确认为 35.70 ms。另测掉线、堵光、强环境光、饱和、校验失败、晚到、掉包、丢同步。实机帧率和延迟均待测。

**短时接触可能在两次策略决策间消失。** 以下每种宽度扫 10 种采样相位 × 15 种决策相位。假设 100 Hz 采样，65% 归一化光损，150 ms 策略周期，不含弹片动态。History 保存带原时间的确认变化，不延长当前按压状态。

| 合成光损持续时间 | 只看策略时刻当前状态 | 同时读取最近按下事件 |
|---|---:|---:|
| 10 ms | 0/150 | 0/150 |
| 15 ms | 5/150 | 75/150 |
| 20 ms | 10/150 | 150/150 |
| 60 ms | 50/150 | 150/150 |
| 150 ms | 140/150 | 150/150 |

同样的噪声模型下，只有满行程光损 20% 的接触，100 个注入样本全部漏报。以上为相位覆盖计数，不代表实车召回率或比赛胜率。应同时测无棋空跑、贴墙、急刹、转向、碰擦、真实推进和卡住。速度变化引起的惯性量级可先看 [机械组的敏感性估算](../tactile/response.json)，不能把印刷件弹性假设当作牛顿标定。

## 板、安装与接线

- [光门板](boards/head.kicad_pcb)及[坐标](boards/head_pins.csv)，每半面一件，22×12×1.6 mm，M2 长孔 4.4×2.4，机械局部 Y=±8 mm。布局从元件面看，图向右是半板 +Y，图向下是半板 +X。光门朝上，板顶 z=10 mm，光轴 z=13 mm，槽底名义 z=11.2 mm。前面板中心 x=131.5、y=±72。其余三面绕 +Z 旋转 90° 整数次。
- [采集板](boards/carrier.kicad_pcb)及[坐标](boards/carrier_pins.csv) 为 65×42 mm，元件面左到右对应机械 +X。U1 的 USB 端向右，U2 缺口朝左，1 脚在左下。C1–C3 在背面。J0–J7 各四孔，顶视从左到右依次为 A、K、E、C，分别接小板同名字母。线号以 CSV 和实物通断为准。J9 为同步信号及地线，1 脚位于右边。
- [单头 STEP](cad/head_local.step)原点为 PCB 顶面中心。[八头 STEP](cad/heads_placed.step) 和 [主控叠层 STEP](cad/stack_placed.step)采用机械车体坐标。以 (0,−6) 为安装中心，复用四摄版预留 x=±38、y=−30/+18 的 Ø3.5 孔，普通轻量顶板需先按实物复核后补孔。两块 84×60×1.5 mm G10 板用 [下板 DXF](cad/insulator.dxf) 和 [上板 DXF](cad/aux_shelf.dxf)。从顶板 z=140 起依次为 5 mm 隔柱、下板、6 mm 隔柱、采集 PCB、15 mm 隔柱和上板。M2.5 内四孔相对中心 x=±30、y=±18。上板预留原超声 Pico 与选通板的绝缘固定空间，需按实物加扎带固定，不挡端口。与雷达和副机转接板互斥。
- [质量初估](cad/geometry.json)只含两块绝缘板、八块传感 PCB 和采集 PCB 的基材，按 1.85 g/cm³ 约 41.55 g。叠层几何最高约 189.6 mm，未含线缆弯折、焊脚和螺帽。先称重整车，检查三向外廓、急停可达、USB 线缆和车轮全行程净空。不得让遮片、走线或扎带拖地、伸出、钩住或覆盖棋子。
- [原厂 EE-SX1320 数据表第 3–5 页](https://www.aratas.com/us-en/system/files/datasheet_pdf/E454-E1.pdf)给出槽宽 2 mm、受光窗口 1×0.3 mm、管脚、编带朝向和焊接限制。**光门本体交给有能力的贴装厂按曲线回流，厂家禁止手工焊该器件。** 核对 A/K 端与 C/E 端方向后才投板，特别留意编带图旋转 180° 后与本板 1 脚标记相符。小板出线从内侧引出，避免焊线热量或拉力传至光门。倾斜遮片在 940 nm 下应实测不透光，外加不透光罩，避免与其它传感器串扰。普通红外 LED 光门与赛题另列的激光系统分开，两者功能不能替代。此处是工程判断，未得到组委会单独确认。
- [KiCad 铜线几何检查](boards/checks.json)给出小板和主板最小异网铜隙 0.410、0.205 mm，平面连通检查通过。[独立复核](build_checks.json)用 kiutils 1.4.8 重新解析 147 个电气焊盘，并用 mpy-cross 交叉编译。**文件供首板审查，尚未在原生 KiCad 跑 DRC，也未经工厂 DFM、贴片方向或实板电气验证。** 先在 KiCad 打开并确认孔槽、封装、阻焊与钢网，按板厂能力复核并打印 1:1，勿直接批量下单。carrier_drill 只作外形和安装孔参考，生产钻孔从 PCB 导出。

### 信号路径

用专用的非无线 [Pico RP2040](https://datasheets.raspberrypi.com/pico/pico-datasheet.pdf)，保留原电子包 A09 的固件及连接。新 Pico 的 Micro-B 数据线接车载主 Pi，电路从 Pico 的 3V3 OUT 取电，共地。不要并接独立电源或将 5 V 加到 GPIO、光门、ADC、参考触点。电机电源隔离后再进行台架采集，所有插拔先断电。先用限流条件验证供电和 USB 电流余量。

| 本板管脚 | 连接 |
|---|---|
| Pico GP16/17/18/19，物理 21/22/24/25 | [MCP3208-CI/P](https://ww1.microchip.com/downloads/en/DeviceDoc/21298E.pdf) DOUT 12、CS 10、CLK 13、DIN 11。SPI0 模式 0，500 kHz |
| ADC 1–8 | 按 CH0–7 顺接八个半面集电极 C |
| ADC 16、15 与 14、9 | VDD/VREF 共 3V3，AGND/DGND 共地。1 µF、100 nF 与 4.7 µF 去耦 |
| Pico GP13，物理 17 | 串 1 kΩ 到 [DMN2056U](https://www.diodes.com/datasheet/download/DMN2056U.pdf) 栅，100 kΩ 下拉，源接地，漏接八路公共 K。每只 A 单独经 470 Ω 接 3V3 |
| 每头 E、C | E 接地，C 由主板 1.5 kΩ 上拉到 3V3，光头内 10 kΩ 跨 C 和 E。A 与 K 一对绞线，E 与 C 另一对，远离电机和开关电源 |
| Pico GP15，物理 20 | 已串 2.2 kΩ 到 J9-1，再到主 Pi 的 BCM17，物理 11。主 Pi 输入端另加 10 kΩ 到地。J9-2 到主 Pi 地。确认未被其他模块占用 |
| 仅台架的基准触点 | 主 Pi BCM27，物理 13，经 10 kΩ 上拉本机 3V3，另串 1 kΩ 接第一片绝缘背衬铜箔。第二片铜箔接主 Pi 地。手推轻触导通变低，移开变高。两片随台架移除 |

按 [Pico 引脚图](https://www.raspberrypi.com/documentation/microcontrollers/pico-series.html) 和 [Pi GPIO 文档](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html) 分清 Pico 的 GP17 与主机的 BCM17。前者选 ADC，后者只读同步，二者不能连在一起。按 3.3 V 和典型 1.1 V 正向压降估算，单个 LED 约 4.7 mA，八路约 37.4 mA。实际应测导通电压、电源纹波和热漂。原厂光电流范围给定于 5 V 测试条件，不能外推本电路灵敏度。

关灯时 10k 与 1.5k 分压约 3561/4095，ADC 原始范围 0–4095。每次先熄灯后点亮，两相均等 450 µs 后顺扫八路。取关灯值减开灯值，降低环境光偏置。若关灯值不在 3170–3870、点亮值触及轨端、差值低于 35 或背景偏离标定 120 计数就拒绝。全暗与断灯难以区分，满行程仍要保留余光。光门与限位实际关系由手测决定。透光漂移、机构卡在可用范围或同时损坏多个元件可能逃过电气自检，赛前逐面检查回弹。

## 从一块半板开始

把 [pico_main.py](pico_main.py) 作为专用 Pico 的 main.py，使用 [MicroPython RP2](https://docs.micropython.org/en/latest/rp2/quickref.html)。正常只向 USB CDC 输出 TC1 行。主机用 Linux、Python 3.10+、libgpiod Python 2.x。用 gpioinfo 查实际 gpiochip 和偏移，Pi 5 的芯片编号可能变化。以下示例的设备名须替换，优先使用稳定的 /dev/serial/by-id 路径。

```bash
python -m hardware_v3.touch_io.capture single --channel 1 --pi --motor-power-isolated --setup protoA --device /dev/ttyACM1 --chip /dev/gpiochip0 --sync-line 17 --out Atrial.json
python -m hardware_v3.touch_io.calibrate single Atrial.json --out Atrial_check.json
```

| 面 | 车体法向 | B 负半面 | A 正半面 |
|---|---|---|---|
| 前 | +X | CH0 | CH1 |
| 左 | +Y | CH2 | CH3 |
| 后 | −X | CH4 | CH5 |
| 右 | −Y | CH6 | CH7 |

半面符号始终按前板局部 Y 随车体旋转。第一块前 A 插 J1。按提示空载、仅轻压指定半板至机构限位、恢复空载。每次准备 4 s，随后稳定 1.5 s。只移动半板，不冲击、不继续向止挡加压。查看 plateaus 中 dark、lit、signal 的中位数，rest_minus_held_counts 应为正且完整方案要求至少 120，回程偏移应小于跨度 10%。建议再换棋子从不同位置轻推，特别检查最靠近支柱的位置。

做固定斜座的重力试验时，先断电固定并检查螺钉，再运行上述 single 命令加 --stationary。三个窗口内全程不触碰、不调角度，日志中 stationary 为 true。每个角度独立采集。此时手压跨度字段不作标定，另取水平手压试验比对。单头报告不能生成可用四面状态。

## 八路标定、延迟和只读接入

```bash
base="--pi --motor-power-isolated --setup car01 --device /dev/ttyACM1 --chip /dev/gpiochip0 --sync-line 17"
python -m hardware_v3.touch_io.capture fit $base --out fit.json
python -m hardware_v3.touch_io.calibrate fit fit.json --out bench.json
python -m hardware_v3.touch_io.capture latency $base --foil-line 27 --channel 0 --seconds 12 --out L0.json
python -m hardware_v3.touch_io.calibrate audit L0.json --bench bench.json --out L0_check.json
# 逐路调整触点，重复 latency 和 audit，依次生成 L1 至 L7
python -m hardware_v3.touch_io.calibrate finish L0.json L1.json L2.json L3.json L4.json L5.json L6.json L7.json --bench bench.json --out timed.json
python -m hardware_v3.touch_io.capture observe $base --seconds 20 --out contacts.json
python -m hardware_v3.touch_io.capture replay --input contacts.json --profile timed.json --out states.json
```

fit 从空载开始，仅按提示按住当前半板，最后回到空载。检查回差、噪声、旁路受力或接线串扰，拒绝其它通道变化超过对应跨度 15% 的装配。按归一化光损设置施密特上下阈值。低噪声时按下约为 30%，释放约 16%，噪声较大时自动上调。这是待实测的调试门限，单位不是 N。

每次 latency 前只给选中的通道装独立薄触点，铜箔不得绷紧半板。起止各留至少 0.5 s 释放状态，期间做至少五次轻触和释放，各保持超过 0.24 s。基准抖动、接触另一半、时钟不符、记录截断、超时、漏报或额外按压都不能生成最终配置。释放时半板可能早于分离先回弹，保留有符号偏差，早于参考超过 30 ms 记失败。报告量到确认该次状态的**数据包到达主机**，不含上层策略排队和执行器延迟。180 ms 是本次诊断允许的最大时间窗，不能当作实测性能。更换弹片、载荷、供电、线束、传感器或安装后重测。未测板载惯性和车速干扰前不闭环使用。

[采集程序](capture.py)用只读文件描述符，GPIO 仅申请输入。Pico 的 GP15 每 50 个 10 ms 扫描产生一次编码脉冲，连续两次脉宽匹配才锁定，计数图样每 256 s 重复。主机清空旧串口队列，每次采集限定 240 s 内，禁止暂停、休眠或重放旧队列。按 [内核 GPIO 时间戳](https://docs.kernel.org/userspace-api/gpio/chardev.html) 和 [libgpiod 输入事件](https://libgpiod.readthedocs.io/en/master/python_line_settings.html)，从 CLOCK_MONOTONIC 过渡到 CLOCK_BOOTTIME 整数纳秒。sample_ns 取本次扫描开始，八路顺扫并非瞬时同时采样。同步残差预算 2 ms，整扫上限 6 ms，接收超过 28 ms、序号丢失、CRC 错误或断线时重新对时。上电和故障恢复后须先观察各路回到空载。

```python
from hardware_v3.touch_io.reader import Reader
from hardware_v3.touch_io.capture import passive, feed, now
from hardware_v3.touch_io.calibrate import read
from hardware_v3.touch_io.history import History

r = Reader(read("timed.json"))    # 默认仅接受 source=pi
h = History()
last = now()
try:
    with passive("/dev/ttyACM1", "/dev/gpiochip0", 17) as poll:
        while True:               # 只读诊断，Ctrl+C 结束
            for e in poll(.008):
                state = feed(r, e)
                if state is not None:
                    h.push(state)
            t = now()
            if t - last >= 150_000_000:
                print(r.snapshot(t), h.between(last, t))
                last = t
finally:
    r.fault("reader_closed")
    h.reset()
```

同一线程顺序处理原始事件。低速策略只读复制的状态，不能阻塞采集线程。state.faces 是前、左、后、右四个字典，分别含 valid、pressed、sample_ns、age_ms、quality 和 reason。quality 仅为与回差边界的归一化余量。两个半面均有效时取逻辑或，过渡期返回 None。无效时整车 valid=false，禁止把 None 当作 False。时间异常或任一面过期时上层同样退回原策略。电气异常和超过 15 s 持续按压锁存未知，卸载排查后新建 Reader。History 只输入每个实际到达的数据包，不输入重复轮询的快照。complete=false 时丢弃该段事件。保持上一时刻曾经按下与当前仍在按下两个概念分开。

## 可选的工程复核

```bash
# cadquery 2.6.1 与 ezdxf
python -B hardware_v3/touch_io/mechanics.py
# shapely
python -B hardware_v3/touch_io/boards.py
# kiutils 1.4.8 与 mpy-cross
python -B -m hardware_v3.touch_io.verify_build --compiler mpy-cross --out verified.json
```

前两项重新生成本目录 cad、boards 中的设计文件，手改前先另存。KiCad 源按毫米生成，焊片坐标、板外形和机械基准同时保留。固件交叉编译只检查到字节码，仍需验证 RP2040 上的 USB 实时性、光门电流、分路负载、线束抗扰和动态标定。
