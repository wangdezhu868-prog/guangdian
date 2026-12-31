# 曝光以后，推板又把棋推到了哪里

[打开双摄复盘](results/consumption/push_view.html) · [首次碰棋回放](contact_view.md) · [独立估计复算](results/push_trials/quality.json) · [原策略槽位试写](results/push_trials/routes.json) · [联调入口](../strategy_v2/mini_execution.md)

**优先把棋子位置推演放在原策略旁边并行记录。** 同一组四条新轨迹，原策略可用槽位有 191 次位置和带正负号的棋值都正确。接触推演配合视觉回退有 476 次。只把修正坐标填回原策略已有的槽位，位置匹配从 242 提高到 334，仍明显少于独立估计的 503。需要进一步解决漏掉的槽位如何恢复，以及是否会把同一枚棋计算两次。目前没有修改车端策略。

## 先看决策时刻的结果

最后四个预先分开的棋阵为 partial、close、gaps、wide，各有 14 枚棋，共 46 个首次接触后曝光的决策时刻。逐帧按 25 mm 半径一对一匹配到该时刻的物理棋心。分母 644 是同一批棋在不同时间的观测机会。每次只计一枚棋的一次机会，不能当作 644 局独立比赛。表中“额外位置”指输出中没有匹配到真棋的位置，可能是错位或重复。

| 输入 | 位置匹配 | 位置和正负分值都对 | 匹配后正负颠倒 | 匹配后分值未知 | 额外位置 |
|---|---:|---:|---:|---:|---:|
| 原策略可用槽位 | 242 | 191 | 7 | 13 | 154 |
| 全程按推板与碰撞推演 | 497 | 422 | 53 | 12 | 61 |
| 仅当前可见且已有跟踪的棋，按最近观测位移外推 | 245 | 243 | 0 | 1 | 11 |
| 推演为主，多枚棋同时冲突时转入可见棋跟踪 | 503 | 476 | 5 | 12 | 23 |

[棋值](../vision/detect.py)沿用将帅 10、车 5、马炮 3、象士 2、兵 1。以红方得分区为例，红方为正、白方标签为负。原策略槽位只存棋色和棋值，所以马与炮等同分棋无法再按名称区分。评估额外位置时包括盲区内仍输出的预测。这里没有把正确次数当作得分，也没有把金球规则改成常规计分。

| 最后四条轨迹 | 首帧检测数 | 首次碰板 | 回退时刻 | 原槽位分值正确 | 推演全程 | 允许回退 | 观测机会 |
|---|---:|---:|---:|---:|---:|---:|---:|
| partial | 14 | 775 ms | 无 | 49 | 144 | 144 | 168 |
| close | 9 | 410 ms | 900 ms | 56 | 27 | 81 | 196 |
| gaps | 14 | 780 ms | 无 | 49 | 159 | 159 | 168 |
| wide | 12 | 1380 ms | 无 | 37 | 92 | 92 | 112 |

**全部回退增益集中在 close 一条轨迹。** 近侧整排棋未被初始化。初始检测到的后排棋受隐藏前排推动，位置恰好接近另一排时会出现棋色对调。该场景 53 次正负颠倒降到 5 次，但仍多于原槽位的 2 次。只按可见棋外推能得到 91 次正确且无正负颠倒，说明当前判定还偏晚。下次重点看首帧盲区，避免把未确认棋值当成可以稳定收入的分数。

## 复盘方法及设计来源

[双摄场景](contact_view_scene.py)沿用现有相机标定、原棋面、对手运动、MuJoCo 碰撞和锁航 294 mm 方板。每组实际运行双摄推理、目标跟踪、ONNX 策略、技能执行和下位机时序模拟，共 18 次控制，17 对曝光可在下一决策使用。车速预算 0.30 m/s。共 13 条合成轨迹。对手仅位于前方，没有挤压棋群。原策略生成运动，其他方法只读相同传感器记录。决策时钟比曝光晚 100 ms。所有估计完成后才用参考坐标、接触和棋名评分。

1. **运动推演**　[PushMemory](push_memory.py)只接收曝光检测、相机可见区域以及曝光和决策时的里程计。在首次看见的棋上建表，最多 32 枚。在上个决策到本次曝光、曝光到本次决策两个已过去的区间内，按两个车位端点插值，每 5 ms 使用原 [MuJoCo 场地](../hardware_v3/coast/short_play.py)和[地面力模型](../hardware_v3/contact_fit/simulation.py)推进，保留棋间碰撞。无对手撞击、无未来车位和仿真棋子编号。动力学使用 [MuJoCo 的步进接口](https://mujoco.readthedocs.io/en/stable/programming/simulation.html)。
2. **位置校正**　借鉴 [SORT](https://github.com/abewley/sort) 的逐帧预测和分配流程，通过 [SciPy 线性分配](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)在毫米坐标内一对一配对，未匹配成本为棋半径 33.5 mm。full 仅用单镜头能完整覆盖的检测中心校正推演，all 使用所有检测。首次观测的类别保留。归档中 full 的判断只查询当前检测与标定域，评估时另用真值统计完整覆盖次数。
3. **可见棋对照**　[Follow](push_follow.py)使用 [OpenCV KalmanFilter](https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html) 的平面匀速模型和 SORT 的位置、速度协方差比例，删除框尺度和长宽比。按棋色、棋名及一个直径内的距离分配，未知类别放行。比较卡尔曼状态直接预测、用最近两次位置及帧间隔外推、带类别要求的推演校正。两帧外推也用滤波预测完成关联，只输出本帧重新配对的棋。首帧速度按零处理。类别在首次检测后保持，首帧漏检的物体不会凭空加入。
4. **回退试验**　[单点冲突](push_guard.py)在任何已知类别与同类最近预测距离大于 33.5 mm 时放弃本段推演。[多点判断](push_consensus.py)在曝光时刻校正前比较同一棋色和棋名、在两份表中都只出现一次的棋。至少两枚且超过半数偏差大于 33.5 mm 时，本次推进余下时间改用可见棋外推。阈值和整段回退是本项目的试验设置，没有把它们归为 SORT 的结论。相同类型重复、首帧漏检、旁车介入都会削弱判据。
5. **计算耗时**　[本机单核计时](push_quality.py)将四个片段重复十遍，预先读完输入。40 次模型建立及首拍的中位数 12.19 ms，P95 为 13.42 ms。640 次后续更新的中位数 2.38 ms，P95 为 3.15 ms，最大 4.55 ms。两条估计分支均运行。未计图像推理、策略、文件读取和消息传输。实车主控的实时性仍需测量。

## 为什么保留几个失败方案

- [中心棋阵](results/consumption/push_memory.json)的第一排在碰板之前已经离开完整覆盖区域。接触后 168 次机会里原策略位置匹配 65 次，原样维持检测为 57 次，所有检测跟随本车平移为 91 次，只用首帧推演为 167 次，用完整入镜检测校正为 168 次。首触五枚棋由 7/60 到 60/60。后者没有获得新的图像检出。把推演里程尺度改成 0.95 或 1.05 后，完整校正分别只剩 143 和 102 次匹配。摩擦系数单独改成 0.24 或 0.40 时仍为 168 次。尺度变化只施加于预测器用的位移，未同步扭曲成像标定。它是敏感度试验。
- [第一批四条变化轨迹](results/push_trials/logs/summary.json)在相同条件下只有 345/490 次位置匹配，原策略 198 次。近排不可见时，推演匹配位置 66 次，其中 62 次正负颠倒。[可见棋对照](results/push_trials/follow.json)能避免这一类错色，代价是漏掉不再入镜的棋。
- [第二批四条变化轨迹](results/push_trials/probes/audit.json)证明单点冲突条件过于敏感。它在四条轨迹上都触发，接触后得到 238/672 次正确，推演全程为 336/672 次。虽然正负颠倒从 66 降到 0，遗漏代价很大。由此引入多点判断，再用[第三批四条轨迹](results/push_trials/check/audit.json)复核。未把用于设计规则的前九条混进最后一表。

## 策略能用到多少

[原路线复算](push_routes.py)先逐拍复现原金球冲刺候选，再对原策略中棋色和棋值一致、距离不超过一枚棋直径的可用槽位一对一更新 XY，保留置信度、年龄、期望值、汇总、对手和选技。四条新轨迹接触后共 46 拍，成功配对 289 次，原坐标匹配 242/644，修正后为 334/644。46 拍的冲刺候选坐标都出现过数值差异，无一拍改变候选是否可用。候选坐标有差异不表示换道、执行新动作或净收益提高。

13 条片段中 221 个用到图像的决策有 33 拍沿用对手历史位置。用决策时对手真值在事后替换 XY，保留速度与年龄，近端绕行和冲刺候选路线均未变化。这批是车在推棋且对手在另一侧的场景，不能替代[对手横穿测试](../strategy_v2/mini_cross.md)。继续保留近端避让，后续可将对手横穿、近排盲区和里程偏差安排在同一时段。

## 复算与回归

项目根目录使用现有 Python 环境，串行执行。双摄页面展示中心棋阵十种基础对照。末批判定、逐帧证据和策略槽位分别查看上面的 JSON。生成新回放使用新的空缺目录，原归档保持只读。

~~~powershell
python -B -m rival_vision.push_view --check
python -B -m rival_vision.push_memory --check rival_vision/results/consumption/push_memory.json
python -B -m rival_vision.push_trials rival_vision/results/push_trials/logs
python -B -m rival_vision.push_follow
python -B -m rival_vision.push_guard rival_vision/results/push_trials/probes
python -B -m rival_vision.push_consensus rival_vision/results/push_trials/check --verify-pixels
python -B -m rival_vision.push_quality --rounds 10
python -B -m rival_vision.push_routes
python -B -m pytest -q rival_vision/test_contact_view.py rival_vision/test_push_memory.py rival_vision/test_push_view.py
python -B -m pytest -q rival_vision/test_push_trials.py rival_vision/test_push_routes.py
~~~

以中心棋阵的[重建命令](contact_view.md)为起点。三批额外轨迹分别用 `python -B -m rival_vision.push_trials tmp/push_logs --generate`、`python -B -m rival_vision.push_guard tmp/push_probes --generate` 和 `python -B -m rival_vision.push_consensus tmp/push_check --generate` 生成。后两条从项目内读取之前的冻结轨迹并单独生成新一批。重新推理需要本机 ONNX、相机与棋子素材。所有方法都未向设备发送数据。
