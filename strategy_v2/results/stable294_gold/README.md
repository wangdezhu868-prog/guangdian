# 在 stable294 常规平局上替换金球控制器

本目录回答一个部署问题。保持原常规策略，仅在真实打平时用冻结的 G17 视觉换线接替纯 PPO 金球，整场能多赢多少局？[登记方案](registration.json) 的 SHA-256 为 5116e03be467f5505cb14d3a51e22f143061e9f4b548dd45963d4138d539d02a。旧常规和金球记录在登记前已经产生，这是一项同赛程迁移检验，应与 [G17 新棋阵盲测](../g17/README.md) 分开阅读。

正式复核完成后查看 [中文报告](report.md)、[逐局数据](pairs.csv)、[常规入口分解](pathways.json)、[核验清单](verified.json) 和 [可带走的复算包](stable294_gold.zip)。选做 [双场地回放](review.html) 展示每个起点的实际轨迹，另附 [介入后对手指令对照](reactions.md)。缺少 verified.json 表示尚未完成正式验收。

## 冻结比较

- 主比较固定 whole 常规策略，两侧只替换加赛控制器。次比较固定 safe_net。另算两常规均有效、十个常规分支均有效、共同打平以及同时变更常规和加赛策略的情形。
- 复用 [stable294_trial](../../stable294_trial.py) 的 96 个标准物理棋阵与 96 个随机物理棋阵，每阵 8 个外部角色各换色，合计 3,072 起点。相同棋阵的 16 局在重抽时绑定，按两域分层进行 16,384 次配对重抽。金球棋阵种子为常规棋阵种子加 800,000，金球开局独立初始化，不继承常规末态。
- 仿真使用 [原金球流程](../../strategy_trials.py)、[原技能执行器](../../closing.py) 和 [稳定求解器](../../stable294_engine.py)。只在我方下发指令前调用 [冻结视觉策略](../../g13_policy.py) 的 VisionPrefix。第 20 或 24 拍的改线只用同拍及之前观测、此前 5 拍本车命令和当拍规划结果。每局至多请求一次。对手命令、裁判和未来位姿只用于事后复盘。
- 我方相机观察对手，对手可用雷达，双方共享定位。主样本保留八种常规角色的各自平局。登记时已知 mirror 和 defender 在金球期使用与 br2 相同的 BR2 控制器，所以登记的六角色对照去掉了这两个别名。后续复查 [规则代码](../../hysteresis_switcher.py) 和 [旧档案](g17_roles.json) 又发现 buzzer、raid、shadow 在金球期使用同一套规则。额外给出四种控制器各计一次的事后敏感性诊断。常规内部四个自博弈角色不在旧金球赛程，不计入本次检验。
- 固定两种常规策略的实际末态，分别读取 [原常规分支](../stable294/) 的得分、健康、风险和选择路径。只有本策略实际打平的起点才启用加赛胜负和加赛风险。单方先得分算胜，同时得分或 60 秒无得分均计非胜。风险按本车出现仿真风险标记的局数统计。
- 两侧各自完整展开全部 3,072 条金球轨迹，包括常规没有打平、常规仿真失效，以及换线器未触发的起点。原 PPO 七项归档字段逐局核对。换线前的命令、姿态和局部输入必须一致，对手同拍指令也应不变。未触发起点还核对终局与全部采样。任何对照漂移都中止正式汇总，不能通过删去漂移局得到提升。
- 旧常规两种策略各有 3,062 个有效起点。whole 直接胜 1,213、打平 1,140，接旧金球后共 1,832 胜。safe_net 直接胜 1,225、打平 1,138，接旧金球后共 1,839 胜。共同打平 1,118。缺失的 10 个常规起点仍在逐局表里，计算保守净胜上下界。以上是旧 PPO 参照，未代表 G17 结果。

## 项目根目录复跑

~~~powershell
$py = ".\.venv-strategy-gpu\Scripts\python.exe"
& $py -B -u -m strategy_v2.stable294_gold_test
& $py -B -u -m strategy_v2.stable294_gold_view --self-test --browser
~~~

两条仅做 CPU 验收。第一条截取 G16 的 1,920 个旧起点，检验历史窗口与下发命令是否重建相同 G11 换线时机。另以旧 PPO 同策略对照验证净增为零，再构造两次加赛翻胜，确认仅常规真实打平的一次改变整场胜负。第二条只将带测试标记的临时样例交给 Edge 验收。

~~~powershell
& $py -B -u -m strategy_v2.stable294_gold collect
~~~

上面一条需要 CUDA。每域先运行 1,536 路原 PPO，再同规模运行 G17。也可分别用 fixed、noise 代替 collect。已写入并通过散列检查的轨迹会跳过。若只有 NPZ 而缺少同名 JSON，程序拒绝覆盖，须先核对异常退出原因。请保留封存目录。

~~~powershell
& $py -B -u -m strategy_v2.stable294_gold final
& $py -B -u -m strategy_v2.stable294_gold_view --browser
& $py -B -u -m strategy_v2.stable294_gold_alias --full
~~~

两域原始轨迹与原常规评估均齐备后，用上面两条 CPU 命令复核并生成可视化。若常规尚未完成，可先将 final 改成 audit，仅复核加赛。浏览器验收可省略 --browser，或用 G17_BROWSER_PYTHON 指定已安装 Playwright 的 Python。复算 ZIP 解压后执行 python -B -I recount.py，仅需 NumPy。它从逐局表独立重建胜方、风险和分层棋阵区间，全面核验指令、位姿和传感历史仍需原始项目数据。

## 数据布局

每个 fixed_ppo、fixed_vision、noise_ppo、noise_vision 分支都有一个 NPZ 和同名 JSON。按角色、阵、红白排序。位置以场地米为单位。qpos 为 400 个控制周期的下发前姿态，cmd 与 skill 已重排为本车、对手。active 为假时姿态和命令清零、技能记 -1，不能从补零数据推断运动。首球或未决终局位置取 settled_q。local 和 tracks 保存第 15 到 24 拍决策所需的观测。state 只保留第 20、24 拍的规划摘要。route 为 0、20 或 24，表示保持 PPO 或实际换线拍。estimate 在提前介入后的晚拍数值不参与控制。回放只选 33 个不等间隔时点，按毫米取整并另列终局，无补帧。

[采集](../../stable294_gold_gpu.py) · [CPU 全量复核](../../stable294_gold_eval.py) · [CSV 独立复核](../../stable294_gold_recount.py) · [离线页面](../../stable294_gold_view.py)
