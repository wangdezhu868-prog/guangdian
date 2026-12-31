# 100 mm 短拨的无动力虚拟门复核

目前没有配套实拍。此入口只看无动力、无墙、单棋的 `free` 试次。它回答两个问题，分别是棋子可能在哪段距离内离开推板，以及最后一段静止画面中整枚棋是否都在同一个预先声明的虚拟门内。**不能据此确认实物拨送、贴地状态、真实比赛得分或回防时间。**

## 先核对空间

台架沿 +X 向右推，+Y 向下。令门前沿为 F、上沿为 T，虚拟门为 `[F,F+400] × [T,T+600]`，进深 400 mm、横向宽 600 mm。仿真中向西侧门推进时 X 方向相反，两者都以门外棋心到前沿的正距离表示起点。台架距离是 `F − 棋心X`，不扣棋半径。

[台架基准](README.md)的贴板棋心名义位置为 (950.5, 428) mm。仅作空间核对，若将前线固定在 x=1050.5，上沿固定在 y=128，则门后沿在 x=1450.5，下沿在 y=728。名义起点恰在虚拟门中线外 100 mm。它相对推架中心偏 72 mm，与理想仿真的车板中线工况有差别。原[探索模板](../coast_io/settings.template.json)最远前线 x=980，无法覆盖这个名义 100 mm 条件。

俯拍基准只有 1500 × 1000 mm。实测可用平整区域，避开导尺、定位块及支架。四角需处于有效标定范围。净空矩形按左、上、右、下顺序填写台架坐标，须包住整个虚拟门、115 mm 门外距离和棋半径并考虑线位误差。核验还要求从停板前一帧起，整枚棋及测量误差始终落在这块区域内。空间不足就保留自由滑行研究，不缩短门深、不移动前线迁就录像。该方案只画虚拟门，不能把后沿当作装得下实物墙和背撑的位置。

## 采集前登记

沿用[原片采集流程](../coast_io/README.md)，隔离电机电源。每条试次创建独立设置，按实测填写标志、半径、镜头、误差、分组和唯一 run_id。采集前将 `front_lines_mm` 和 `top_lines_mm` 各改为仅一个坐标，整批共用同一门、台架、镜头和赛面。给不同棋子保留各自的 piece_id。门线必须独立预定，不能由试次终点或实拍离板帧反选。

在采集 Pi 上从完整项目根目录执行。下面文件名与 run_id 是占位符，四个环境变量须来自实测净空。程序只读取文件和启动时钟，不开相机。

```bash
python -B -m hardware_v3.coast.goal_check declare --lens top_K.json --settings setup_a.json setup_b.json --clear-mm "$LEFT_MM" "$TOP_MM" "$RIGHT_MM" "$BOTTOM_MM" --out plan.json
```

把打印出的规范化 JSON 摘要独立记入原试验表，在核验机上将原记录填入环境变量 `PLAN_SHA256`。先保存声明，再在**同一次 Pi 启动**下沿用 `coast_io.capture take` 采集。重新启动后须先做新的批次声明。每条保留原始 `metadata.json` 与 `raw.y8`。摘要、启动标识和 CLOCK_BOOTTIME 顺序检查可排查误用文件，无法证明本地记录未被人为重写。保存纸面登记和完整录像以便复核。

## 核验与判读

在离线电脑上从同一项目根目录运行，`--trial` 后依次为原 run_id 和原片目录。每次输出新文件。未提交的登记试次列于 `missing`，不能将其算作成功。重复原片、错镜头、已有角点、合成来源或时间不符会报错，修复原始记录问题后再核验。

```bash
python -B -m hardware_v3.coast.goal_check verify --plan plan.json --sha256 "$PLAN_SHA256" --lens top_K.json --trial a raw_a --trial b raw_b --out result.json
python -B -m pytest -q -p no:cacheprovider hardware_v3/coast/test_goal_check.py hardware_v3/coast/test_validate_window.py
```

- `conditional_distance_mm` 以 [tracking.measure](../coast_io/tracking.py) 判定的首个开缝采样为右端点。上一帧须在近板带，间隔不超过原有 36 ms，至少四个采样且此后每一帧都满足间隙大于两倍位姿误差加 1 mm。若真实分离在两个曝光中点之间、期间棋心沿 +X 单调前进，则距离在 `[F−X清晰−E, F−X近板+E]`，E 为位姿与线位误差上界之和。近板不等于受力，间隙采样也不能排除帧间反碰。假设不成立时不能采用该区间。
- `distance_check` 只在整个区间落入 [85,115] mm 时为 inside，部分重叠为 uncertain，完全分离为 outside，没有可用区间为 missing。`near_clear_y_offsets_mm` 保留两端棋心相对虚拟门中线的横向偏移，不主张零偏差。
- `whole_at_rest` 沿用原有末尾 450 ms 静止平台。逐帧用 [analysis.margin](../coast_io/analysis.py) 取到四边的最小距离减实测半径。所有采样扣误差后都严格大于零才判 in，全部加误差仍小于零才判 out，压线和跨界为 uncertain。`extra_margin_at_rest` 另核对 10 mm 研究余量。
- `conditional_100mm_observed` 要求距离区间在目标内，开缝后可证实从门外进门，最终整枚在内。仅跨过一次、最后又滑出时不会通过。该字段只描述有条件的二维观测。`match_score` 始终为空，`auto_apply` 及 `validated_release` 均为 false。

同一原片还可交给[自由段核验](validate_window.md)估算减速度。该估计依赖终点，不能再用同一个终点充当独立预测证据。若要核对仿真预测，使用 [transfer](../coast_io/transfer.py) 在单独的 fit 试次选择参数，在未参与选择的 holdout 试次仅以开缝后首四帧初始化，分别报告终点误差、压线判错、未决与缺测。低速滑行无法证明主动机构可达到假设的离板速度。
