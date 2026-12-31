# 金球 10 号推送段的 CPU 可选实验

用于核对 [mini_plan_warp.py](mini_plan_warp.py) 的 mode 2（push）和 [mini_plan_kernel.py](mini_plan_kernel.py) 的 merge。只在离线回放中显式选用。默认控制器、原 portable 源码、模型与历史归档保持原样。

## 构建与复现

在项目根目录运行。构建步骤只使用 Python 标准库。试验类本身只依赖原 portable 技能库与 NumPy。测试另需项目中的 Warp、pytest 和 onnxruntime。

~~~powershell
python -B -m strategy_v2.mini_push_gen
python -B -m pytest -q -p no:cacheprovider strategy_v2/tests/test_mini_push.py
~~~

[生成器](mini_push_gen.py) 从 [portable/skills.py](portable/skills.py) 提取 10 号的候选生成、推条和进场几何、向量化整片估分以及特征布局，构建 [mini_push_candidates.py](mini_push_candidates.py)。它检查源代码锚点和三段 318 mm 筛查，再做语法解析。已存在且内容一致的产物不会被重写，遇到不同文件会停止，便于人工核对。运行时直接导入生成文件，无动态源码替换。离线使用时在原有策略包的 strategy_v2 目录额外放入 mini_push.py 和生成的 mini_push_candidates.py 即可，原打包文件不会自动包含它们。

## 改了哪一项

1. [PushSkillLibraryCPU](mini_push.py) 先完整执行原评估。只有金球阶段、剩余时间足够、原滤波器的对手位置有效时才做补充搜索。
2. 补充搜索只看原先在推送起点到终点之间因静态 315 mm 包络被拒的 10 号候选。相同半场坐标、棋子信念和对手估计贯穿两次评估。没有清空对手信号或读取未来位置。
3. 我车至进场第一点、第一点至第二点、第二点至推送起点三段仍分别检查 318 mm。进场尝试顺序、时间上限、整片棋子的估分、侧向碰棋扣分和对手距离风险扣分沿用原计算。未启用其他实验里的短边分支、临时换路或强制切换。
4. 只有新分数严格大于原分数加 0.0001 时，才一起替换 10 号的评分、可行性特征、六个航点和推送阶段。比较沿用 Warp 的单精度加法。其余技能不写入。每次评估后 `inserted` 表示当拍是否替换了候选，不能据此认定网络选中、执行器已提交或底盘已运动。
5. 执行器直接继承原版。原有的 280 ms 近端预测、328 mm 静态包络和横移避让仍然工作。对手信念的有效年龄也沿用原版，规划小于 1.8 秒，执行小于 1.5 秒。该试验不解决相机旧帧重用或运动预测问题。

## 从离线观测调用

下面是测试中覆盖的最小调用方式。它用一个人工棋子观测包检查技能库接入，只返回软件请求，不与设备通信。场地坐标用 mm，时间用秒。请在新一局开始前选择技能库，避免中途丢失原执行器的路线。

~~~python
from strategy_v2.mini_push import BLITZ, PushSkillLibraryCPU
from strategy_v2.portable_runtime import PortableLivePolicy

bot = PortableLivePolicy("red", opponent_source="camera")
bot.skills = PushSkillLibraryCPU(bot.side)
bot.reset(golden=True)
packet = dict(units="mm", frame="field", time_s=0.,
              pieces=[dict(x=1500., y=1000., team="red", value=1)])
request = bot.command(packet, own_xy=(2200., 1000.),
                      opponent_xy=(850., 1000.), elapsed_s=0.)
print(bot.skills.inserted, bot.skills.best_aff[BLITZ], request["skill"])
~~~

也可沿用 [rival_vision/closed_loop.py](../rival_vision/closed_loop.py) 的离线视觉入口。示例使用现有模型包和合成双摄场景，按原流程走相机识别、跟踪和金球控制器，配置只作用在这一份实例的 sprint。合成画面未必触发 10 号候选替换。若换成已录制的材料，保持原回放文件夹、标定、延迟和输入顺序，两次分别新建原版与试验实例。

~~~python
from pathlib import Path
from tempfile import TemporaryDirectory
from rival_vision.closed_loop import models, replay, synthetic
from strategy_v2.whole294_live import WholePolicy
from strategy_v2.mini_push import PushSkillLibraryCPU

with models() as model_path, TemporaryDirectory() as tmp:
    folder = Path(tmp)
    motion, *config = synthetic(folder)
    car = WholePolicy("red", record_only=True, models_root=model_path)
    car.sprint.skills = PushSkillLibraryCPU(car.sprint.side)
    report = replay(folder, dict(motion, golden=True), *config, car, 75.,
                    trace_policy=True, trace_route=True)
~~~

## 证据边界

本机 30 项回归全部通过。测试在 Warp 的 CPU 设备上直接运行 plans 和 merge，对照原候选、推送段放宽后的候选、最终评分、六个特征、航点和推送阶段。覆盖两席镜像、原候选更优或更差、进场仍被挡、近端继续横移、对手估计过期、余时不足、短边竖推以及普通阶段。测试使用确定性的局部输入，单精度与 NumPy 的舍入差异使任意临界值或并列解仍需另验。测试包含上面的最小控制器调用，未覆盖完整双摄视觉示例。

额外搜索有 CPU 耗时。未测目标板延迟、真实制动距离、识别误差和实车接触，不能据此断言实车可以安全通过，也不能从候选替换次数推出胜率。默认部署不启用此实验。

## 同一组图像输入的完整复核

[离线回放](../rival_vision/push_playback.py)分别构建两份只记录的控制器。试验组在重置前给 `car.sprint.skills` 指定本页的类，普通回推、双摄检测和金球 ONNX 权重不变。每一拍都核对己方位置、对手估计、棋子记忆与摘要相同，核对结果见[逐拍记录](../rival_vision/results/consumption/push.json)。

在白方 16 次调用中，14 次恢复冲刺候选，7 次网络前向的技能选项改变。算上沿用的提议，有 12 次从 9 号变为 10 号。两版均未主动请求切换，仍执行 0 号回推。红方 16 次均未改变。两版两色的速度请求与心跳预览分别一致，底盘发送数均为零。合成相机与给定轨迹的复现不能替代真实车位反馈。

~~~powershell
python -B -m rival_vision.push_playback
python -B -m pytest -q -p no:cacheprovider rival_vision/test_push_playback.py
~~~
