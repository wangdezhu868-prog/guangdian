"""One 120 s pixel-to-policy match with the 14-class YOLO11n detector."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from arena import Car, TEAMS, in_goal
from contact_model import Arena
from perception import body_blocks_ray
from win_lab.players import POLICIES, player
from replay import pack_stroke, write_replay
from vision.detect import Calibration, annotate, save_image
from vision.tracking import PieceMap
from vision_net.data import make_bank
from vision_net.infer import load_detector


ROOT = Path(__file__).resolve().parent
SIZE = 512
NEAR, FAR = 155., 955.
NEAR_HALF, FAR_HALF = 70., 400.
SCALE = (SIZE-1)/(FAR-NEAR)
AXES = ((1,0),(0,1),(-1,0),(0,-1))


def camera_calibration():
    # Rectified axes follow the selected vehicle face, the raw camera sees a trapezoid.
    return Calibration(dict(frame="robot", image_size_px=[SIZE,SIZE], pixels_per_mm=SCALE,
        image_points=[[0,511],[511,511],[511,0],[0,0]],
        plane_points_mm=[[NEAR,-NEAR_HALF],[NEAR,NEAR_HALF],[FAR,FAR_HALF],[FAR,-FAR_HALF]]))


class CameraRenderer:
    """Only this renderer and the separate referee logger can read chess truth."""
    def __init__(self, world, font, seed):
        self.cal = camera_calibration()
        bank = make_bank([font])
        rng = np.random.default_rng(seed)
        self.sprites = {}
        for p in world.pieces:
            choices = bank[f"{p.team}_{p.kind}"]
            self.sprites[p.id] = (choices[rng.integers(len(choices))],rng.uniform(0,360))
        d = self.diameter = round(67*SCALE)
        yy,xx = np.ogrid[:d,:d]
        self.alpha = np.clip(d/2-np.hypot(xx-(d-1)/2,yy-(d-1)/2)+.3,0,1)[:,:,None]

    def render(self, world, team, face):
        car = world.cars[team]
        enemy = world.cars["white" if team=="red" else "red"]
        nx,ny = AXES[face]
        def xy(x,y):
            dx,dy=x-car.x,y-car.y
            return ((dx*nx+dy*ny-NEAR)*SCALE,(-dx*ny+dy*nx+FAR_HALF)*SCALE)
        def poly(bounds):
            x0,y0,x1,y1=bounds
            return np.int32([xy(x0,y0),xy(x1,y0),xy(x1,y1),xy(x0,y1)])
        canvas = np.full((SIZE,SIZE,3),90,np.uint8)
        cv2.fillConvexPoly(canvas,poly((0,0,3000,2000)),(170,191,184))
        cv2.fillConvexPoly(canvas,poly((0,700,400,1300)),(152,166,204))
        cv2.fillConvexPoly(canvas,poly((2600,700,3000,1300)),(200,182,154))
        w,h = world.config.car_width/2,world.config.car_height/2
        for p,body in zip(world.pieces,world._pieces):
            px,py=xy(p.x,p.y)
            d=self.diameter
            left,top=round(px-d/2),round(py-d/2)
            x0,x1=max(0,left),min(SIZE,left+d)
            y0,y1=max(0,top),min(SIZE,top+d)
            if x0>=x1 or y0>=y1: continue
            if body_blocks_ray(car.x+nx*150,car.y+ny*150,p.x,p.y,enemy,w,h): continue
            sprite,base_angle=self.sprites[p.id]
            center=(d-1)/2
            angle=base_angle+face*90-math.degrees(body.angle)
            face_img=cv2.resize(sprite,(d,d),interpolation=cv2.INTER_AREA)
            face_img=cv2.warpAffine(face_img,cv2.getRotationMatrix2D((center,center),angle,1),
                                    (d,d),borderValue=(24,24,26))
            ys,xs=slice(y0-top,y1-top),slice(x0-left,x1-left)
            alpha=self.alpha[ys,xs]
            canvas[y0:y1,x0:x1]=canvas[y0:y1,x0:x1]*(1-alpha)+face_img[ys,xs]*alpha
        cv2.fillConvexPoly(canvas,poly((enemy.x-w,enemy.y-h,enemy.x+w,enemy.y+h)),(95,103,86))
        raw=cv2.warpPerspective(canvas,self.cal.inverse,(SIZE,SIZE),borderValue=(90,90,90))
        return cv2.GaussianBlur(raw,(3,3),.4)


def sensed_state(world, team, tracker):
    # Onboard navigation proxy: own pose exact, opponent detectable up to 1 m.
    # This message has no accessors for the referee's chess or score state.
    own=world.cars[team]
    cars={}
    for k,car in world.cars.items():
        if k==team or math.hypot(car.x-own.x,car.y-own.y)<=1000:
            cars[k]=Car(car.x,car.y,car.vx,car.vy)
    pieces=[SimpleNamespace(**p) for p in tracker.snapshot(world.time)["pieces"]]
    return SimpleNamespace(config=world.config,time=world.time,limit=world.limit,
                           golden=False,pieces=pieces,cars=cars)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,default=7719)
    ap.add_argument("--model",type=Path)
    ap.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    ap.add_argument("--font",default="C:/Windows/Fonts/simfang.ttf")
    ap.add_argument("--hz",type=float,default=2.)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--red",choices=POLICIES,default="scatter")
    ap.add_argument("--white",choices=POLICIES,default="direct")
    ap.add_argument("--out",type=Path,default=ROOT/"results")
    args=ap.parse_args()
    if not 1<=args.hz<=3: ap.error("Use an aggregate capture cadence of 1–3 Hz per car")
    cv2.setNumThreads(1)
    world=Arena(args.seed)
    renderer=CameraRenderer(world,args.font,args.seed)
    network=load_detector(args.model,device=args.device,threads=args.threads)
    maps={team:PieceMap(ttl_s=2.5) for team in TEAMS}
    controllers=[player("red",args.red),player("white",args.white)]
    histogram={t:Counter() for t in TEAMS}
    latency=[]
    calls=0
    next_camera=next_log=0.
    logs=[]
    peak_frame=-1
    args.out.mkdir(exist_ok=True,parents=True)
    started=perf_counter()
    while True:
        if not world.finished and world.time+1e-8>=next_camera:
            for i,team in enumerate(TEAMS):
                face=((calls//2)+2*i)%4
                car=world.cars[team]
                image=renderer.render(world,team,face)
                start=perf_counter()
                packet=network.detect(image,renderer.cal,(car.x,car.y,90*face))
                latency.append(1000*(perf_counter()-start))
                calls+=1
                maps[team].update(packet,now=world.time)
                h=histogram[team]
                h["frames"]+=1
                h["detections"]+=len(packet["pieces"])
                h["unknown_kind"]+=sum(p["kind"]=="unknown" for p in packet["pieces"])
                h["empty_frames"]+=not packet["pieces"]
                if team=="red" and len(packet["pieces"])>peak_frame:
                    peak_frame=len(packet["pieces"])
                    save_image(args.out/"neural_match.jpg",annotate(image,packet))
            next_camera+=1/args.hz
        states=[sensed_state(world,t,maps[t]) for t in TEAMS]
        commands=None if world.finished else [c.control(s) for c,s in zip(controllers,states)]
        if world.finished or world.time+1e-8>=next_log:
            logs.append(dict(t=round(world.time,3),s=list(world.score()),
                c=[[round(world.cars[t].x),round(world.cars[t].y)] for t in TEAMS],
                p=[[round(p.x,1),round(p.y,1)] for p in world.pieces],
                g=[p.id for p in world.pieces if p.grounded and in_goal(p.x,p.y,p.team)],
                a=[pack_stroke(c,s) for c,s in zip(controllers,states)],
                v=[{"p":[[p.id,round(p.x),round(p.y),p.team,p.kind,round(world.time-p.last_seen,2)]
                          for p in s.pieces],"c":{k:[round(c.x),round(c.y)] for k,c in s.cars.items()}}
                   for s in states]))
            next_log+=.5
        if world.finished: break
        world.step(*commands)
    elapsed=perf_counter()-started
    record=dict(seed=args.seed,policies=[args.red,args.white],view="local",mirror=False,engine="pymunk",
        openings=[args.red,args.white],car=[300,300],meta=[[p.id,p.team,p.kind] for p in world.pieces],
        frames=logs,score=list(world.score()),time=world.time)
    write_replay(record,args.out/"neural_match.html")
    if calls!=2*math.ceil(120*args.hz-1e-7):
        raise RuntimeError(f"Unexpected network call count {calls}")
    report=dict(model=network.model_path.name,sha256=hashlib.sha256(network.model_path.read_bytes()).hexdigest(),
        runtime=network.runtime,device=network.device,dtype=getattr(network,"dtype","float32"),
        ort_threads=args.threads if network.device=="cpu" else None,seed=args.seed,
        font=Path(args.font).name,regulation_s=world.time,openings=[args.red,args.white],
        final_score=list(world.score()),neural_calls=calls,per_team=histogram,
        total_wall_s=round(elapsed,2),total_detector_s=round(sum(latency)/1000,2),
        full_detector_median_ms=round(float(np.median(latency)),2),
        full_detector_p95_ms=round(float(np.percentile(latency,95)),2),
        capture_hz_each_vehicle=args.hz,per_face_hz=args.hz/4,tracker_ttl_s=2.5,
        camera_near_far_mm_from_car_center=[NEAR,FAR],camera_near_far_half_width_mm=[NEAR_HALF,FAR_HALF],
        camera_resolution_px=[SIZE,SIZE],frame_count=len(logs),
        assumptions="Four fixed, tilted local cameras polled in turn. Ideal chess-top-plane calibration. "
        "Rendering synthesizes texture, rotation, perspective and vehicle occlusion. Own pose and opponent "
        "pose within 1000 mm come from an independent exact navigation proxy. Controller chess inputs "
        "come exclusively from YoloDetector.detect and PieceMap. One synthetic match is a smoke test.")
    (args.out/"neural_match.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
