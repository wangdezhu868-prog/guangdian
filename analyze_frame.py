"""From one camera exposure to a ranked, physically checked four-face push (mm)."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

from arena import Car
from contact_model import Config
from policy_lab.controller import ranked_strokes
from sweep_rollout import rollout
from vision.detect import read_image, read_json, write_json


def analyze(packet, team, robot, opponent=None, remaining=120., cfg=None, shortlist=12, objective="margin"):
    if packet.get("frame") != "field" or packet.get("units") != "mm":
        raise ValueError("Input must be calibrated to field mm")
    cfg = cfg or Config()
    for pose in [robot] + ([] if opponent is None else [opponent]):
        if (not all(map(math.isfinite, pose)) or not cfg.car_width/2 <= pose[0] <= 3000-cfg.car_width/2
                or not cfg.car_height/2 <= pose[1] <= 2000-cfg.car_height/2):
            raise ValueError("Car center must leave room for its full footprint")
    if opponent is not None and abs(robot[0]-opponent[0]) < cfg.car_width and abs(robot[1]-opponent[1]) < cfg.car_height:
        raise ValueError("Car footprints overlap")
    if not 0 < remaining <= 120 or shortlist < 1:
        raise ValueError("Use remaining in (0,120] and shortlist >= 1")
    scene = [p for p in packet["pieces"] if p.get("grounded", True)]
    if len({p["id"] for p in scene}) != len(scene):
        raise ValueError("Piece IDs must be unique within a frame")
    if team not in ("red","white") or objective not in ("margin","rate"):
        raise ValueError("Invalid team or ranking objective")
    if any(not (0 <= p["x"] <= 3000 and 0 <= p["y"] <= 2000) for p in scene):
        raise ValueError("Piece centers must be finite and on the field")
    cars = {team: Car(*robot)}
    if opponent is not None:
        cars["white" if team=="red" else "red"] = Car(*opponent)
    state = SimpleNamespace(config=cfg,time=0.,limit=remaining,cars=cars,
                            pieces=[SimpleNamespace(**p) for p in scene])
    plans=[]
    for stroke in ranked_strokes(state,team,top=shortlist):
        route=[list(point) for point in stroke.route]
        length=sum(math.dist(a,b) for a,b in zip([robot,*route],route))
        plans.append(dict(action=stroke.action,route=route,push_start=stroke.start,push_end=stroke.end,
                          piece_ids=list(stroke.piece_ids),eta_s=.45+length/cfg.max_speed,
                          expected_own_delta=0.,expected_opp_delta=0.,utility=0.))
    if plans[0]["push_start"] is not None:
        for plan in plans:
            sim = rollout(scene, team, robot, opponent, plan, cfg, remaining)
            plan.update(rollout=sim,expected_own_delta=sim["own_delta"],
                        expected_opp_delta=sim["opponent_delta"],eta_s=sim["seconds"],
                        utility=sim["margin_delta" if objective=="margin" else "margin_per_s"])
        key = "margin_delta" if objective == "margin" else "margin_per_s"
        def ranking(plan):
            sim = plan["rollout"]
            if sim["margin_delta"] > 0:
                return sim[key], -sim["seconds"], sim["own_progress_point_mm"]
            return sim[key], sim["own_progress_point_mm"], -sim["seconds"]
        plans.sort(key=ranking, reverse=True)
        if plans[0]["rollout"]["margin_delta"] < 0:
            plans.insert(0, {"action": "observe", "route": [list(robot)], "push_start": None,
                             "push_end": None, "piece_ids": [], "expected_own_delta": 0.,
                             "expected_opp_delta": 0., "eta_s": 0., "utility": 0.})
        mode = "pymunk_static_opponent" if opponent is not None else "pymunk_no_opponent_observed"
    else:
        mode = "navigation"
    return {"units": "mm", "frame": "field", "team": team, "objective": objective,
            "car_size_mm":[cfg.car_width,cfg.car_height],
            "robot": list(robot), "opponent": opponent, "observations": scene,
            "evaluation": mode, "candidates": plans}


def render_plan(result, output, config):
    from PIL import Image, ImageDraw, ImageFont
    out = Image.new("RGB", (1252, 910), "#f6f7f2")
    draw = ImageDraw.Draw(out)
    def font(size):
        for file in ("C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                     "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(file, size)
            except OSError:
                pass
        return ImageFont.load_default()
    def px(x, y):
        return 26+x*.4, 76+y*.4
    def rect(x0, y0, x1, y1, fill, line=None, width=1):
        draw.rectangle((*px(x0,y0),*px(x1,y1)), fill, line, width)
    draw.text((26,12),"单帧推棋建议",font=font(27),fill="#163c35")
    plan = result["candidates"][0]
    sim = plan.get("rollout")
    metric = (f"复算分差 {sim['margin_delta']:+.1f}　移动 {len(sim['moved_ids'])} 枚　"
              f"用时 {sim['seconds']:.1f} s" if sim else "几何估计")
    draw.text((1224,25),metric,font=font(19),fill="#35564e",anchor="ra")
    rect(0,0,3000,2000,"#fcfcf9","#546860",3)
    rect(0,700,400,1300,"#f6dcd3","#b67763",2)
    rect(2600,700,3000,1300,"#dae6ee","#7c99aa",2)
    draw.text(px(200,755),"红门", font=font(17), fill="#9b554d", anchor="mm")
    draw.text(px(2800,755),"白门", font=font(17), fill="#546f81", anchor="mm")
    a, b = plan["push_start"], plan["push_end"]
    if a and b:
        axis = 0 if abs(b[0]-a[0])>abs(b[1]-a[1]) else 1
        half = (config.car_width,config.car_height)[axis]/2
        cross = (config.car_height,config.car_width)[axis]/2
        d = math.copysign(half,b[axis]-a[axis])
        lo,hi = sorted((a[axis]+d,b[axis]+d))
        if axis==0: rect(lo,a[1]-cross,hi,b[1]+cross,"#e5eedc")
        else: rect(a[0]-cross,lo,b[0]+cross,hi,"#e5eedc")
    route = [result["robot"], *plan["route"]]
    for start, end in zip(route,route[1:]):
        draw.line((px(*start),px(*end)), fill="#14755c", width=3)
    moved = set(sim["moved_ids"] if sim else plan["piece_ids"])
    ends = {p[0]: p[1:] for p in sim["end_positions"]} if sim else {}
    for p in result["observations"]:
        if p["id"] in ends and p["id"] in moved:
            end = px(*ends[p["id"]])
            draw.line((px(p["x"],p["y"]),end), fill="#b6baa5", width=1)
            draw.ellipse((end[0]-8,end[1]-8,end[0]+8,end[1]+8), outline="#888a62", width=1)
    for p in result["observations"]:
        x,y=px(p["x"],p["y"])
        draw.ellipse((x-13,y-13,x+13,y+13),fill="#28302d",
                     outline="#d2a328" if p["id"] in moved else "#646a63",width=3)
        draw.text((x,y),str(p["id"]),font=font(11),fill={"red":"#ff8d79","white":"white"}.get(p["team"],"#e2c677"),anchor="mm")
    for i, pos in enumerate((result["robot"],result["opponent"])):
        if pos is None: continue
        x,y=pos
        rect(x-config.car_width/2,y-config.car_height/2,x+config.car_width/2,y+config.car_height/2,
             "#b3cec2" if not i else "#d3dce1","#50665b",2)
        draw.text(px(x,y),"我方" if not i else "对手",font=font(15),fill="#24392f",anchor="mm")
    draw.text((26,879),"数字为本帧棋子编号　金环为预计移动棋　细线连接推前位置与复算落点　绿色为车体路线与推板扫过带",font=font(15),fill="#486357")
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    out.save(dest)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="camera image with --calibration, or detections JSON")
    ap.add_argument("--calibration")
    ap.add_argument("--model", type=Path,help="YOLO11n weights: .pt for CUDA, .onnx for CPU")
    ap.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    ap.add_argument("--templates",help="Explicitly use the older template baseline with this template directory")
    ap.add_argument("--yaw", type=float, default=0)
    ap.add_argument("--team", choices=("red","white"), default="red")
    ap.add_argument("--robot", type=float, nargs=2, required=True)
    ap.add_argument("--opponent", type=float, nargs=2)
    ap.add_argument("--remaining", type=float, default=120)
    ap.add_argument("--car-width", type=float, default=300)
    ap.add_argument("--car-height", type=float, default=300)
    ap.add_argument("--shortlist", type=int, default=12)
    ap.add_argument("--objective", choices=("margin","rate"), default="margin")
    ap.add_argument("--output", default="results/frame_plan_300.json")
    ap.add_argument("--map", help="optional PNG of the best shortlist candidate")
    args=ap.parse_args()
    if not math.isfinite(args.yaw) or abs((args.yaw+45)%90-45) > 5:
        ap.error("四面推带假设车身与场地轴平行。请先闭环对正至相邻的 90° 方向（本工具容差 5°）。")
    dims = [args.car_width, args.car_height]
    if round(args.yaw/90) % 2:
        dims.reverse()
    config=Config(car_width=dims[0],car_height=dims[1])
    if args.calibration:
        calibration=read_json(args.calibration)
        image=read_image(args.input)
        pose=[*args.robot,args.yaw]
        if args.templates:
            if args.model: ap.error("Choose either ONNX weights or template baseline")
            from vision.detect import Detector
            packet=Detector(calibration,args.templates).detect(image,pose)
        else:
            from vision_net.infer import load_detector
            model=load_detector(args.model,device=args.device)
            packet=model.detect(image,calibration,pose)
    else:
        packet=read_json(args.input)
    result=analyze(packet,args.team,args.robot,args.opponent,args.remaining,config,args.shortlist,args.objective)
    write_json(args.output,result)
    if args.map: render_plan(result,args.map,config)
    best=result["candidates"][0]
    print(f"{len(result['observations'])} pieces | {best['action']} | {result['evaluation']} | {args.output}")


if __name__=="__main__":
    main()
