# fuse294 常规赛与 G18 金球联测

[登记方案](plan.json) · [原常规方案](../fuse294/design.json) · [G18 新棋阵专项](../g18/report.md) · [单车使用](../g18/PORTABLE.md)

本目录只验证同一批常规对局进入金球后，改用冻结的 G18 是否能多赢整场。登记 SHA-256 为 303c6ef8e2bc8ce7df4a2141fc5f3d9e5ce9ceea5a1957dcec9bd7abf72f46a5。登记时已有常规赛和旧 PPO 的加赛结果，禁止混进 G18 独立盲测或据此重新训练。两个试验结论分别报告。

正式验收后查看 [整场报告](report.md)、[全起点明细](pairs.csv)、[独立复算](recount.json)、[证据摘要](verified.json) 和 [离线复算包](fuse294_gold.zip)。可选 [真实平局回放](review.html) 展示各打法实际打平后的加赛过程。没有 verified.json 时不能把旧档案测试当作新联测结果。

## 三个问题的分母

| 比较 | 参照 | 候选 | 旧常规共同有效 | 此前只替换常规的净胜差 |
| --- | --- | --- | ---: | ---: |
| 主比较 | whole + PPO | whole + G18 | 3,059 | 0 |
| 次比较 | whole + PPO | mean_gate + G18 | 3,058 | +9 |
| 探索 | whole + PPO | fused + G18 | 3,058 | −1 |

主策略 whole 常规独胜 1,165，真实打平 1,180，接原 PPO 时加赛胜 666，合计 1,831。旧赛程把两条加赛策略都设为同一 PPO 时，主比较必须净增零。次比较与探索对照只用各自两条常规路径的共同有效起点，在该行先算换常规策略的贡献，再算 G18 对候选常规平局的贡献。不能用不同分母的总胜局数相减。

另报三条常规策略各自固定时的加赛替换结果、真实平局子集、三策略共同有效和所有十条常规分支都健康的敏感性结果。所有 3,072 个排定起点都写入逐局明细，无效常规局不当作平局。缺失起点一律按 ±1 胜给出净胜界限。风险按整局是否出现我方仿真违规标记计数，金球标记只在实际打平时加入。标记未按裁判实际处罚折算。

## 确保比较有效

- 复用 [原始赛程](../../fuse294_trial.py) 及 [配对金球流程](../../strategy_trials.py)。标准域常规起始种子 38,100,000、扰动域 38,110,000。每域各 96 阵。金球种子独立加 800,000，采用同一物理随机化种子 13,850。常规结束后重新开局，不延续末态。
- 每域均按 buzzer、br3、ppo、raid、br2、shadow、mirror、defender 排序，再按棋阵和本车红白换色。一个棋阵贡献 16 个相关起点。原八角色全部保留，但金球期 br2、mirror、defender 共用同一控制器，buzzer、raid、shadow 共用同一规则。另报只保留 ppo、br2、br3、raid 的纯金球敏感性。不能把八个角色当作八个不同的金球对手。
- 采用 [guarded 引擎](../../stable294_guarded.py) 和固定朝向的 294 mm 双车。共享定位，我方相机、对方可用雷达。每域一次完整 PPO 重跑和一次完整 G18 展开，均为 1,536 路，总计 6,144 条实际轨迹，未按常规是否打平选择性采集。与原 PPO 七字段逐项完全一致才接受。不同于 G18 专项，本轮 G18 只跑一次，旧 PPO 也没有全程轨迹供逐拍比对。
- CPU 复核重建两条新轨迹的共同前缀、未触发局、首球计分、同拍对手命令和真实可用输入。还从原常规棋子终停位置重建得分，按域、角色、棋阵和执方关联。对手未来指令和仿真真值仅用于验证或显示。G18 在首次 G11 机会选择是否换线，早改被否决后不再晚改。否决局没有实际换线的反应轨迹。
- 主比较按每域 96 个完整棋阵分层重抽 16,384 次，报告 95% 百分位区间。任何原 PPO 漂移、金球无效或容量故障都中止正式汇总。主下界不高于零、风险局增加或两物理域任一项净胜非正均不建议进一步晋级。其他比较只作诊断，不自动部署。

## 复跑

从项目根目录执行下列命令。第一组只读档验收和核对登记。网页临时测试会混用已结束的旧档案作为交互夹具，不保存任何模拟成绩。

~~~powershell
$py = ".\.venv-strategy-gpu\Scripts\python.exe"
& $py -B -u -m strategy_v2.fuse294_gold dry
& $py -B -u -m strategy_v2.fuse294_gold lock
& $py -B -u -m strategy_v2.fuse294_gold_view --self-test --browser
~~~

第二组需要 CUDA。也可分别用 fixed 和 noise 替代 collect，独立进程按域运行。已匹配散列的批次不会覆盖。

~~~powershell
& $py -B -u -m strategy_v2.fuse294_gold collect
~~~

最后一组仅用 CPU。浏览器检查需要 Edge 和 Playwright，默认使用 PATH 中的 Python，可用 G17_BROWSER_PYTHON 指定解释器，省略 --browser 仍生成可视化。

~~~powershell
& $py -B -u -m strategy_v2.fuse294_gold final
& $py -B -u -m strategy_v2.fuse294_gold_view --browser
~~~

离线统计包解压后执行 python -B -I recount.py，仅需 NumPy。逐局表的 board 是常规棋阵，gold_board 是加赛棋阵。role 对应登记顺序的 0 至 7，side 为红 0 白 1，noise 为标准 0 扰动 1。offered 和 route 取 0、20 或 24，表示未出现、3.00 秒或 3.60 秒。预估对手方向的离线回放按决策点对齐，不等间隔取样，坐标取整至毫米，无轨迹插值。

[GPU 采集](../../fuse294_gold_gpu.py) · [全量复核](../../fuse294_gold_eval.py) · [独立表格复算](../../fuse294_gold_recount.py) · [离线回放](../../fuse294_gold_view.py)
