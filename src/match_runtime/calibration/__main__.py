"""生成、导出或校验 Mini 四项标定，不连接设备或发车。"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

from . import WHEELS, export, load, template


GUIDE = """
在项目根目录运行，装配名 Mini01 和原轮 stock 可按实物替换。
  python -B -m src.match_runtime.calibration init src/match_runtime/calibration/measurements --setup Mini01
  python -B -m src.match_runtime.calibration export src/match_runtime/calibration/measurements --setup Mini01 --out src/match_runtime/calibration/device.json
  python -B -m src.match_runtime.calibration check src/match_runtime/calibration/device.json

一小时安排以已有标靶、镜头内参、同步俯拍和独立停机保护为前提。每行 evidence 填
本批次目录下的原始证据相对路径。保留所有失败记录。由现场复核人核对档案和预算，
摘要只检查文件变化。角度锁定，F/B/L/R 为车体前、后、左、右，速度均为正幅值。

  0–15 分  camera.csv
    使用 hardware_v3/field/README.md 的 lens 和 survey fit 平面结果。两路各填光心
    前、右、高，单位 mm。延时取曝光到主结果可用的 P95，不能用图像拷贝时间。
  15–35 分  braking.csv
    见 hardware_v3/brake_fit/grip.md。最终轮组四面各测一次空载及同数带载。
    pieces 与 retained 分别填 0 和 empty，或棋数和 yes。掉棋不能用作带载标定。
    command_mm_s 为量化命令，ground_mm_s 为进入地速。peak_mm 为首次写完零帧
    至停稳的最大车心前冲。allowed_mm 取预先认可的可接受距离，未知留空。
    空载另填已进入限力段、过零前同步测得的两次地速 v0、v1 和间隔 interval_ms。
    用该段减速度相对 1800 mm/s² 的比值标定施力面，例如向前制动对应 B。
    停距按运动面记录，不可将含通信和 GMR 的整段延迟再叠加到下位机模型。
  35–45 分  slip.csv
    原轮 stock 与硅胶轮 silicone 按相同方向、命令档测量。encoder_mm_s 填独立
    标定后的编码器速度。残差为编码器减地速。允许绝对误差按事前预算填，未知留空。
  45–60 分  neutral.csv
    见 hardware_v3/brake_fit/neutral.md。此表 face 指换向前的来向，与旧表相反。
    同轮、同面、同负载、同来速档和供电的两次记录通过配对才填 paired 为 yes。
    分别填写直接与插零的实际减速度，以及预先约定的最低插零/直接比值 min_ratio。
    ready_ns 与 write_ns 为主机决策就绪与首个改变命令写完时间。仿真通信参数仅取
    四次主机等待的最大值。原厂 D 反馈无法证明控制器采样，缺证时 mcu_trace 留空。
    有独立采样证据时，填单次 CSV 路径。表头为 run_id,face,event,ns,axis_mm_s 。
    rx 表示完整帧收到，sample 表示控制拍采到的平滑前目标，按同一板端时钟递增，
    按来向投影取正、零、负，截至首次反向采样。须确实采到零与反向，接收间隔至少
    10 ms。不能用串口回显、轮速过零或模拟时间代替真实目标采样。

每次只使用同一场地、控制器和装配配置。合成演练须指定 --source synthetic。
匿名、未复核或未达标时保持 0.30 m/s、关闭插零。达标后才填 --reviewer 工号，
--field-limit 仅可填经场地验证的 0.30 至 0.65 m/s。两路须各低于 120 ms，
四向空载和带载实际来速均须覆盖量化档且停距、轮地残差合格。插零另查四向配对
制动比和目标采样。导出仅给出能力上限，Controller 仍须显式选择，不能自动启用。
"""


def main():
    parser = ArgumentParser(description=__doc__,epilog=GUIDE,formatter_class=RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(dest="action",required=True)
    for name in ("init","export"):
        p = tasks.add_parser(name,epilog=GUIDE,formatter_class=RawDescriptionHelpFormatter)
        p.add_argument("folder",type=Path)
        p.add_argument("--wheel",choices=WHEELS,default="stock")
        p.add_argument("--setup",required=name=="export",default="")
    p.add_argument("--source",choices=("pi","synthetic"),default="pi")
    p.add_argument("--field-limit",type=float,default=.30)
    p.add_argument("--reviewer",default="")
    p.add_argument("--out",type=Path,required=True)
    tasks.add_parser("check").add_argument("path",type=Path)
    args = parser.parse_args()
    if args.action=="init":
        template(args.folder,setup=args.setup,wheel=args.wheel)
        return
    if args.action=="export":
        export(args.folder,args.out,setup=args.setup,wheel=args.wheel,source=args.source,
               reviewer=args.reviewer,field_limit=args.field_limit)
    data = load(args.out if args.action=="export" else args.path)
    print(data["setup"],data["control"],data["blocked"])
    print("unverified neutral directions", [f for f,v in data["neutral"].items() if not v["passed"]])


if __name__=="__main__":
    main()
