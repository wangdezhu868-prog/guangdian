# Mini 294 · 直清、对手反应与第二次决策

[交互复盘](results/relay/review.html)　·　[无设备联调包](results/relay/mini_relay_lab.zip)　·　[接入说明](relay_use.md)　·　[金球 G10](results/g10/金球G10时序观察.md)　·　[试架与器件清单](../hardware_v3/near_touch/README.md)　·　[三盘 3MF](../hardware_v3/near_touch_print/README.md)

## 现在怎么打

**保留 read 和金球 PPO 作为默认，车端新模型只记录。** 在仿真中，最值得复验的操作是常规赛剩 18 秒时，对仍在守门的车额外开放一次直清机会。先前的试探条件不变。特别关注对面模仿我方或长期守门的局面。对手类型用于复盘，部署时看不到这个标签。

1. 102 秒处在守门阶段、追踪新鲜，若原有估分特征差低于 −0.14，仍按原计划试探。试探会依据位置选择侧翼、逼回防或直接清门。否则只有已冻结的树模型认为直清收益大于零且严格高于试探时才改为直清。其余保持原反馈。没有在 78 秒提前离门。
2. 从实际执行的路线取 11 个观测，每 300 ms 更新“如果没出击，双方会怎样”和“出击后对手如何反应”的估计。仿真中用同一初始状态的两条轨迹产生配对标签。实车只能观察一条。五方向按对手运动指令分类，无法直接读取其目标或证明它被欺骗。
3. 105 秒有新观测才允许重算。比较延续、改清门和改送棋，预测接下来 1.2、3、6 秒的动作方向、场区、回防和离门。保守方案把预期常规胜平负效用差减去 0.35 倍模型分歧和 0.15 倍新增预警概率，最高值超过 0.025 才换。此处是两次明确战术选择，后续速度反馈仍每 150 ms 运行。没有在 111 秒做第三次换招。

## 第一问，新增直清机会有用吗

在 RTX 4060 Laptop GPU 上运行两批未用于上轮筛选的棋阵。每批 96 阵 × 12 种对手 × 两侧，合计 4,608 个起点。每个起点在 102、105 秒分叉，8 个终局分支含一个重复留守对照，共 36,864 个常规终局，36,803 个通过健康检查。8 个外部对手各配套金球，3,072 次有效，其中 14 次仍未决，未决不记胜。另 4 个同族对手为冻结的 read、press、chase、returner。它们共 1,536 个自博弈起点，单算常规胜平负效用。训练数据来自固定干预和冻结策略，没有在线更新对手或进行新一轮 PPO 梯度训练。

|外部配对组|有效起点|旧阈值胜|开放直清胜|实际改动|翻胜 / 失胜|
|---|---:|---:|---:|---:|---:|
|标准物理|1,534|934|934|108|4 / 4|
|随机物理|1,534|831|838|104|7 / 0|
|合计|3,068|1,765|1,772|212|11 / 4|

主比较用两方案所选路线都有效的起点，常规平局共享该起点的金球结果。胜率 **57.53% → 57.76%**，提高 0.228 个百分点。按物理域分层、整棋阵成组重采样 16,384 次，95% 区间为 **[0.000, 0.489]** 个百分点。两边出现新增预警的局数均为 127。预先要求下限严格大于零且预警局数不增加，本次未达到。已实际改动的 212 局中，镜像 124 局净增 4 胜，守门 87 局净增 3 胜，跟随 1 局没变。其余对手没有新增出击。该分组是事后观察。

在四种路线都可用的 3,064 个外部配对上，基础 read 为 1,741 胜，重复 read 为 1,744，旧阈值为 1,764，开放直清为 1,771。重复同动作也有数值漂移。相对 read 开放直清多 30 胜，但新增预警局多 1，不能用这个对照替代主比较。同族 1,535 个有效配对，常规胜 1 平 0.5 负 0 的总和仅增加 2。另有 1,696,000 次速度选择在 CPU 复算，索引和输出误差均为零。预警和仿真碰撞无法代替实物制动验收。

[预先写定的比较](results/relay/protocol.json) · [多路仿真和检查](relay_arena.py) · [统计表](results/relay/report.json) · [前版研究](Mini294守门时机与触板验证.md)

## 第二问，能看出对手改变方向吗

[GRU 与三专家网络](relay_net.py) 以 58 维观测、8 个相对变化和 72 维首招先验作为每步输入，隐层 48。以旧动作和出击后的对手方向构成 25 种联合标签。标准物理组按棋阵拆成训练 2,062、验证 554 条合格动作样本，三个种子，每个训练 32 轮。合计 245,931 个参数，训练导出流程 17.61 秒。另按相同拆分训练 [ExtraTrees](relay_tree.py) 作独立对照。在看到标准组汇总后加入此对照，未用随机组拟合。

下表是随机组外部对手、102 和 105 秒均能跟踪且八路都有效的 1,624 个首招样本。两种首招来自同一起点，有时会执行相同技能，故行数不能当成独立比赛数。方向标签为 104.10 至 104.85 秒六拍的平均指令。第 105 秒读数属于事后识别。AUC 越大越好，Brier 越小越好。

|时刻与方法|维持原动作下的方向准确率|出击后方向准确率|是否改变方向 AUC|改变方向 Brier|
|---|---:|---:|---:|---:|
|102 秒旧网络|58.50%|59.05%|0.769|0.1536|
|102 秒 GRU|57.57%|57.33%|0.731|0.1649|
|103.2 秒 GRU|59.48%|57.27%|0.780|0.1531|
|103.2 秒树|62.50%|61.21%|0.799|0.1475|
|105 秒 GRU|64.84%|74.32%|0.804|0.1537|
|105 秒树|71.55%|87.81%|0.832|0.1410|

看完首 1.2 秒，GRU 判断是否改向的 Brier 较自身初值降低 0.0118，按棋阵重采样 95% 区间为降低 0.0054 至 0.0181。它仍未显示出对旧网络的稳定优势。仅看实际触发的 226 个外部起点，旧网络初始 AUC 为 0.864，更新至 103.2 秒的 GRU 为 0.854，树为 0.848。去掉重复首招后，105 秒树的事后方向准确率为 87.91%。

从 105 秒重新向前预测，全部 1,624 条合格首招各对比三个续招，三个时距的方向准确率为 58.95%、55.60%、51.03%，预测换招能否引起对手改向的 AUC 为 0.749、0.798、0.798。仅看选择器实际触发的 226 个起点，三个时距的准确率为 70.21%、69.47%、69.17%，其中多数类基准为 55.46%、56.19%、56.78%。这些均为模拟器下的条件概率。

[同拆分模型对照](results/relay/comparison.json) · [ONNX](results/relay/model/relay.onnx) · [训练记录](results/relay/model/trained.json) · [车端代码](relay_live.py)

## 第三问，看懂了就该换招吗

随机物理组 1,525 个外部起点的 8 个终局分支均有效。先执行同一套首招选择器，实际出击 226 次。离线对完整分支选择续招时，只看已执行的首招及其观测。相同行动复用同一条轨迹。其他动作只生成标签和对照。

|105 秒处理|改招数|胜场|相对延续|
|---|---:|---:|---:|
|延续|0|834|基准|
|保守 GRU|152|832|−2|
|不扣风险的 GRU|219|828|−6|
|ExtraTrees|107|832|−2|
|有机会就清门|226|836|+2|
|有机会就送棋|226|822|−12|

保守 GRU 比延续的差为 −0.131 个百分点，95% 区间 [−0.985, 0.723]。固定清门也未显示稳定优势。152 次改招中，18 次翻胜、20 次失胜，14 次从常规胜直接变常规负。清门 122 次净增 1 胜，送棋 30 次净失 3 胜。把 152 条所选路线扣风险后的常规效用增量相加为 +8.20，而实际常规效用差为 −2.00，说明收益估计偏乐观，不能仅靠预测方向选招。

[逐局改招审计](results/relay/post.json)显示，只有 12 次改招让对手在 108 秒的五分类指令不同，其中 2 次翻胜、5 次失胜。同一方向的速度和位置仍可能不同。以“骗到对手”为奖励容易偏离取胜目标。

### 在复盘中先看这两局

选“改招失胜”，再用棋阵下拉选择。左侧是保持 102 秒出击路线，右侧是 105 秒改招。两局的对手都是 mirror。对手在续招和改招两条路上，108 秒方向标签均为停。

- **22010020，白方。** 直清后延续为 9∶7，转送棋为 4∶7。第 18 枚是本方 5 分棋。105 秒在 (2080,1222) mm，延续时 117.6 秒的采样已入区，120 秒停表时在 (2947,1066)。改送棋后停表在 (1986,1691)。得分差来自漏送一枚棋。它在第 105 秒还没有入区。
- **22010001，红方。** 120 秒按棋位算两路均为 4∶8，静止裁决为 14∶8 和 4∶8。没有保存静止时每枚棋的坐标，无法从停表图确定具体的 10 分来源。复盘对此局单独提示。

[逐棋数据](results/relay/discs.json)按原仿真裁判的完全入区判定，基于毫米取整位置。38 个胜负翻转的局面中有 37 个在 120 秒算出的两路比分都与静止结算相同。其余局面只信静止比分。19 个可比的改招失胜局中，9 局有至少一枚 105 秒已入区、延续路线仍得分、改招后失分的本方棋。样本只覆盖胜负翻转，不能当作全部动作的风险率。

下一批应优先记录静止棋位和速度，预先固定两个比较。其一，保留首招后不再改送棋。其二，预测当前在区棋及在途棋的保分概率，在损失上界可接受时才二次出击。需用全新棋阵对照，先前的 38 局只用于查错。门前对手类型只用于评估，不给策略输入。用新样本检验保分倾向会不会放弃原本可翻盘的机会。

## 金球、硬件与实车联调

- [G10 时序观察](results/g10/金球G10时序观察.md)和[金球回放](results/g10/review.html)复用 G9 留出 960 个起点，CPU 另训时序模型，不把旧局重复加进上述 GPU 场数。4.20 秒慢推误报 61 → 28，漏报 5 → 14。按 3.60 秒预警换线的 42 局仍为 32 胜。未来 0.60 秒确实发生单侧新触棋时，判对对手半区为 77.53%，包含无事件、双侧和提前终局的五分类为 60.18%。所以只记录。
- 按 Mini 麦轮、四面平推、294 mm 名义外包络、车头方向基本固定。原厂承力孔距和净载荷待实测。按所给第一轮通知第 5、8 页，不做藏棋、盖住棋子或抬起棋子的闭合底舱。整车外形按 300 mm 限制，质量需低于 2.5 kg。本轮打印件用于手推试验，不占车上称重额度。没有接驱动器、采集实物或采购。
- [单面 STEP](../hardware_v3/near_touch/single.step)及[装配图](../hardware_v3/near_touch/assembly.png)让 D54 近摄和触板对准同一枚棋。先用一套 A 面、Camera Module 3 Wide、EE-SX1320 头板、Pico 和 Pi。已生成 [01](../hardware_v3/near_touch_print/01_frame.3mf)、[02](../hardware_v3/near_touch_print/02_base.3mf)、[03](../hardware_v3/near_touch_print/03_sensor.3mf) 三盘，适配 220 × 220 mm 床面，8 个实体通过回读，PETG 实心理论 430.86 g 含拆除的 T04。已有 A 触板和 D54 且可以给旧 T05 加工底部沉孔，则仅印 01 和 N02a，约 267.66 g。先查底面无螺钉凸出，再手推。
- [13 组采集](../hardware_v3/near_touch/采集.md)与[同步回放](../hardware_v3/near_touch_io/README.md)。名义全压几何可见约 95.4%，合成贴板 42 图上 165 mm 裁剪认对色 38 张，色与种均对 14 张。改为 160 mm 分别是 39、19。暂留原裁剪，实物重标定后优先对照 160 mm。混合延迟、掉帧和错色干扰下等待 150 ms 的 100 次合成试验为 52 次正确、1 次错色、47 次拒判。触板无法独立区分被推棋子的数量、阵营和分值。

## 复现

在原项目根目录用下列环境。第一组可对现有产物直接执行。解压的便携包只跑 [CPU 接口说明](relay_use.md) 里的命令。

```powershell
$gpu = ".\.venv-strategy-gpu\Scripts\python.exe"
& $gpu -B -m strategy_v2.relay_verify
& $gpu -B -m pytest -q -p no:cacheprovider strategy_v2/tests/test_relay.py strategy_v2/tests/test_g10.py hardware_v3/near_touch/test_rig.py hardware_v3/near_touch_io/test_near_touch.py
```

从零复现实验在单独项目副本进行，保留此前 pulse、G9、G10、硬件和模型文件，使用空的 `strategy_v2/results/relay/model` 与空的父输出目录。已有结果有防覆盖保护。树训练使用系统 Python 的 sklearn 1.6.1。仿真器并行浮点计算可能出现漂移。下列命令按顺序执行，若某步退出非零应检查后再继续。

```powershell
$gpu = ".\.venv-strategy-gpu\Scripts\python.exe"
New-Item -ItemType Directory -Force strategy_v2/results/relay/model
& $gpu -m strategy_v2.relay_protocol freeze
& $gpu -m strategy_v2.relay_arena freeze
& $gpu -m strategy_v2.relay_net freeze
& $gpu -m strategy_v2.relay_protocol standard
& $gpu -m strategy_v2.relay_protocol random
& $gpu -m strategy_v2.relay_arena standard
& $gpu -m strategy_v2.relay_data standard
& $gpu -m strategy_v2.relay_net fit
python -B -m strategy_v2.relay_tree
& $gpu -m strategy_v2.relay_arena random
& $gpu -m strategy_v2.relay_report
& $gpu -m strategy_v2.relay_compare
& $gpu -m strategy_v2.relay_post
& $gpu -m strategy_v2.relay_discs
& $gpu -m strategy_v2.relay_view
& $gpu -m strategy_v2.relay_verify | Set-Content strategy_v2/results/relay/cpu.json -Encoding ascii
.\.venv-strategy-gpu\Scripts\python.exe -B -m pytest -q -p no:cacheprovider strategy_v2/tests/test_relay.py strategy_v2/tests/test_g10.py hardware_v3/near_touch/test_rig.py hardware_v3/near_touch_io/test_near_touch.py hardware_v3/tactile_fit/test_weigh.py strategy_v2/tests/test_pulse.py strategy_v2/tests/test_g9.py strategy_v2/tests/test_g8_gold.py strategy_v2/tests/test_g8_results.py strategy_v2/tests/test_lanes.py strategy_v2/tests/test_lanes_recorder.py strategy_v2/tests/test_watch.py strategy_v2/tests/test_endplan.py strategy_v2/tests/test_feint_plan.py strategy_v2/tests/test_mind.py tests/test_watch_alt.py hardware_v3/tactile/test_tactile.py hardware_v3/touch_io/test_touch.py | Out-File strategy_v2/results/relay/tests.txt -Encoding utf8
& $gpu -m strategy_v2.relay_pack
```

[171 项回归测试](results/relay/tests.txt)通过。[本机 CPU 核验](results/relay/cpu.json)中，单独反应网络 1、5、11 步的 P95 分别为 0.55、0.59、0.60 ms，不含初始模型、感知、通信和底盘。48 条样例 ONNX 与 CUDA 最大差约 0.00012。导出有动态批量 GRU 提示，已分别检查批量及单条前缀。红白各 800 帧只读模式与原方案动作一致，另用强制选择验证两次进入和复位。压缩包在独立目录解压后测试，校验见 [bundle.json](results/relay/bundle.json)。

## 参考与借鉴界限

对手表示和混合专家参考 [He 等，ICML 2016](https://proceedings.mlr.press/v48/he16.html) 及[作者实现](https://github.com/hhexiy/opponent)。分层规划参考 [HOP，ICML 2024](https://proceedings.mlr.press/v235/huang24p.html)。按己方动作预测交互和未来测量参考 [GameFormer](https://github.com/MCZhi/GameFormer)、[Direct Future Prediction](https://github.com/isl-org/DirectFuturePrediction) 与 [LIAM](https://github.com/uoe-agents/LIAM)。这里复用公开方法的建模思路和已有工程，未完整复现这些论文的模型或搜索算法。首招阈值、风险折扣与时刻是本项目实验条件。
