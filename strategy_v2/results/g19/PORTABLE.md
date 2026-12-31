# Mini 294 金球单车影子接口

只返回建议，所有响应均带 executed=false。没有硬件写入。以 3.00 s 的 G18 首次换线为前提，在 3.60 s 生成两步预案，在 4.80 s 用实际的 3.60 s 历史和新观测复判。G19 尚未通过胜率检验。

在解压根目录安装 NumPy 和 onnxruntime，使用 Python 3.10 以上版本。首次运行先做逐文件哈希检查和样本复放。

~~~powershell
python -B -I smoke.py
python -B -m strategy_v2.g19_online --example 0
python -B -m strategy_v2.g19_online --input my_match.jsonl
~~~

最后一个命令需要自备单局 JSONL。每行一个字典。样本在 strategy_v2/results/g19/examples.json 的各个 frames 里，包含 11 类正常会话，来源为留出金球起点。真实流式使用如下。

~~~python
from strategy_v2.g19_online import Session
s = Session()
s.reset()
for frame in aligned_frames:
    result = s.feed(frame)
    log_advice(result)
    if result["next"] is None:
        break
~~~

- 从开局计，tick 为整数，步长 150 ms。首次 20，后续只允许上次返回的 next。active 取布尔，终局立即送 false 并停用。match 和 clock 必须是非空且局内固定的字符串，side 为红 0、白 1。ticks 是 t−5 到 t 的六个连续整数，asof=t。外层需真实对齐时间、判断掉帧和实际延迟，不能用重写时间戳掩盖失步。
- local 是 6×28 的本车状态和估计，字段顺序见 [g7_options](../../g7_options.py) 和 [g5_option](../../g5_option.py)。own 是 t−5 至 t−1 的 5×2 个本车实际下发请求 vx、vy，单位 m/s。局部跟踪用毫米和秒。相邻查询重叠帧须一致。勿把本拍或对手命令传入。
- route 需要 tracks 和 state。tracks 为相同六拍的 32×6 棋迹，按场地 x、y 毫米坐标、估计棋色、棋值、年龄秒、置信度排列，空槽年龄为负。state 是技能 0、2、10 的预计时长（不可行填 10000）、当前技能、原 PPO 拟选技能、切换位共六项。3.00 s 无机会才允许在 3.60 s 补查 route，补查后结束。若有机会而否决则直接结束。
- 已在 3.00 s 采纳建议才可进入 plan。3.60 s 传 confirmed_skill 为已确认的技能整数，4.80 s 传 confirmed_action 为 3.60 s 已确认的动作编号。上层未采纳或执行链断裂即停用该会话。不要伪造确认。终局、异常和错序均须结束，下一局另行 reset。
- advice.recommend 为 0 继续、1 降速、2 横让。provisional 是两步中预想的第二步，不提前发送。paired 是相对继续的胜局差、预警局差估计，按 00、01、02、10、11、12、20、21、22 或复判三项排列。当前动作为第一个数字。跟踪过期时仅返回 stale 和继续。仿真动作保留原避碰，速度上限与实现条件见完整包的 g19_gpu.motion。实车要测制动和短脉冲响应。
- probabilities 按继续、降速、横让，分别给出 0.6、1.2 s 后六种对手指令类分布。directions 的 toward_us 表示沿 x 向我方门一侧，toward_them 为反向，up 为场地 y 减小，down 为 y 增大，ended 表示终局。active_change 是两个分支均未终局且指令类别不同的联合概率。运动预测无法证明对方主观意图。当前由 ExtraTrees 选择，GRU 只显示预测。
- 本套件没有原始摄像头处理、底盘通信、执行器和硬件安全链。接口耗时只含 CPU 查询，不含图像、定位与执行。严禁直接用本包替换比赛控制。
