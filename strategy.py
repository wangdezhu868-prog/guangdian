"""Fixed-heading, four-face sweep planning. Field coordinates and speeds are mm, mm/s."""
import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


WIDTH, HEIGHT, R = 3000., 2000., 33.5
VALUES = dict(king=10, rook=5, horse=3, cannon=3, elephant=2, advisor=2, pawn=1)
MEAN_VALUE = 45 / 16
POLICIES = ("rush", "raid", "scatter", "edge", "adaptive")
OTHER = {"red": "white", "white": "red"}


@dataclass
class Settings:
    car_width: float = 240.
    car_height: float = 240.
    max_speed: float = 650.


def attr(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def goal_x(team):
    return 0. if team == "red" else 2600.


def in_goal(x, y, team):
    lo = goal_x(team)
    return (x > lo+R) & (x < lo+400-R) & (y > 700+R) & (y < 1300-R)


def distance_to_goal(x, y, team):
    lo = goal_x(team)
    return np.hypot(np.maximum.reduce([lo+R+10-x, x-(lo+400-R-10), np.zeros_like(x)]),
                    np.maximum.reduce([710+R-y, y-(1290-R), np.zeros_like(y)]))


def segment_intersects_box(a, b, lo, hi):
    """Slab test also handles vertical/horizontal route segments."""
    enter, leave = 0., 1.
    for i in (0, 1):
        delta = b[i] - a[i]
        if abs(delta) < 1e-8:
            if a[i] < lo[i] or a[i] > hi[i]:
                return False
        else:
            t0, t1 = sorted(((lo[i]-a[i])/delta, (hi[i]-a[i])/delta))
            enter, leave = max(enter, t0), min(leave, t1)
            if enter > leave:
                return False
    return True


def path_to(pos, target, opponent, xy, cfg, approach_axis=None):
    """Try direct and dogleg paths; evaluate swept car footprint during approach."""
    start, end = tuple(pos), tuple(target)
    w, h = cfg.car_width, cfg.car_height
    routes = [[end], [(start[0], end[1]), end], [(end[0], start[1]), end]]
    if approach_axis is not None:
        # Travel around the back of the desired strip before engaging the face.
        cross=1-approach_axis
        half=(w,h)[cross]/2
        for side in (-1,1):
            lane=min((WIDTH,HEIGHT)[cross]-half,max(half,end[cross]+side*(half+2*R+50)))
            first,last=list(start),list(end)
            first[cross]=last[cross]=lane
            routes.append([first,last,end])
    if opponent is not None:
        ox, oy = opponent
        for x in (ox-w-65, ox+w+65):
            if w/2 <= x <= WIDTH-w/2:
                routes.append([(x, start[1]), (x, end[1]), end])
        for y in (oy-h-65, oy+h+65):
            if h/2 <= y <= HEIGHT-h/2:
                routes.append([(start[0], y), (end[0], y), end])
    choices = []
    for route in routes:
        prev, dist, early_hits = start, 0., 0
        waypoints = []
        blocked = False
        for pt in route:
            length = math.dist(prev, pt)
            if length < 1.:
                continue
            if opponent is not None:
                lo = (ox-w-10, oy-h-10)
                hi = (ox+w+10, oy+h+10)
                if segment_intersects_box(prev, pt, lo, hi):
                    # A pre-existing overlap may be escaped by moving away.
                    outward = sum((prev[i]-opponent[i])*(pt[i]-prev[i]) for i in (0,1))
                    if not (lo[0] <= prev[0] <= hi[0] and lo[1] <= prev[1] <= hi[1]
                            and outward >= 0 and not (lo[0]<pt[0]<hi[0] and lo[1]<pt[1]<hi[1])):
                        blocked = True
                        break
            if len(xy):
                delta = np.subtract(pt, prev)
                t = np.clip((xy-prev) @ delta / length**2, 0, 1)
                offsets = np.abs(xy - prev - t[:, None]*delta)
                early_hits += np.count_nonzero((offsets[:,0] < w/2+R-6) &
                                               (offsets[:,1] < h/2+R-6))
            dist += length
            waypoints.append(list(pt))
            prev = pt
        if not blocked:
            choices.append((dist+early_hits*1250, dist, early_hits, waypoints))
    return min(choices, key=lambda c:c[0]) if choices else None


def navigation(action, pos, target, opponent, xy, cfg):
    path = path_to(pos, target, opponent, xy, cfg)
    if path is None:
        return idle(pos)
    return dict(action=action, route=path[3] or [list(pos)], push_start=None, push_end=None,
                piece_ids=[], expected_own_delta=0., expected_opp_delta=0., utility=0.,
                approach_crossings=int(path[2]), eta_s=round(path[1]/cfg.max_speed+.3,2))


def idle(pos):
    return dict(action="observe", route=[list(pos)], push_start=None, push_end=None,
                piece_ids=[], expected_own_delta=0., expected_opp_delta=0., utility=0.,
                approach_crossings=0, eta_s=.6)


def value_arrays(pieces, team):
    """Expected scoring mass of each token; confidence is a heuristic, not a calibration."""
    own, enemy = [], []
    for p in pieces:
        label = attr(p, "team")
        tc = min(1.,max(0.,attr(p, "team_confidence", 1.)))
        kc = min(1.,max(0.,attr(p, "kind_confidence", attr(p, "confidence", 1.))))
        own_prob = (.5 if label not in OTHER else .5+(1 if label==team else -1)*tc/2)
        val = MEAN_VALUE + kc * (VALUES.get(attr(p, "kind"), MEAN_VALUE) - MEAN_VALUE)
        own.append(own_prob*val)
        enemy.append((1-own_prob)*val)
    return np.array(own), np.array(enemy)


def make_candidates(xy, team, mode, cfg):
    """Enumerate full-width face strokes. Several entries per lane allow bypassing a rear group."""
    output = {}
    home_sign = -1 if team == "red" else 1
    for axis, sign in ((0,home_sign), (1,1), (1,-1), (0,-home_sign)):
        size = (WIDTH, HEIGHT)[axis]
        cross_size = (HEIGHT, WIDTH)[axis]
        half = (cfg.car_width, cfg.car_height)[axis]/2
        face = (cfg.car_height, cfg.car_width)[axis]/2
        u, v = sign*xy[:,axis], xy[:,1-axis]
        lanes = {round(float(z)/90)*90 for z in v}
        if axis == 0:
            lanes.update((820, 1000, 1180))
        rows = set()
        for lane0 in lanes:
            lane = min(cross_size-face, max(face, lane0))
            section = np.sort(u[np.abs(v-lane) < face+R-3])
            if not len(section):
                continue
            targets = []
            if mode in ("scatter","edge"):
                if mode=="edge" and axis!=1:
                    continue
                if abs(lane-cross_size/2)>300:
                    continue
                center = sign*size/2
                # Separate the selected strip from the pile, or convey it to the long wall.
                targets = [(mode, center+530 if mode=="scatter" else (size-65 if sign==1 else -65))]
            else:
                if axis == 0 and sign == home_sign and mode!="raid":
                    targets.append(("collect", sign*(180 if team=="red" else 2820)))
                if axis == 1 and mode!="raid" and abs(lane-(goal_x(OTHER[team])+200))>200:
                    targets.append(("align", sign*(985 if sign==1 else 1015)))
                if axis == 1 and abs(lane-(goal_x(OTHER[team])+200)) <= 245 and mode!="rush":
                    targets.append(("clear", sign*(1410 if sign==1 else 590)))
                if axis==0 and sign==home_sign and mode!="rush":
                    # A shallow entry in the opponent's goal can be cleared away from that goal.
                    ox = goal_x(OTHER[team])
                    targets.append(("clear", sign*(ox+560 if ox==0 else ox-160)))
            for action, disc_end in targets:
                goal_center = sign*min(size-half,max(half,sign*(disc_end-half-R)))
                indices = {0}
                if len(section)>1:
                    indices.update((len(section)//2, len(section)-1))
                for idx in indices:
                    start = sign*min(size-half,max(half,sign*(section[idx]-half-R-24)))
                    if goal_center-start < 55:
                        continue
                    rows.add((action, float(lane), round(float(start),1), float(goal_center)))
        if rows:
            output[(axis, sign)] = sorted(rows)
    return output


def rank_sweeps(pieces, team, pos, opponent=None, cfg=None, remaining=120., mode="adaptive", top=3,
                golden=False):
    cfg = cfg or Settings()
    if team not in OTHER or mode not in POLICIES:
        raise ValueError("Unknown team or policy")
    pieces = [p for p in pieces if attr(p, "grounded", True)]
    xy = np.array([(attr(p,"x"),attr(p,"y")) for p in pieces], dtype=float).reshape(-1,2)
    if np.any(~np.isfinite(xy)) or np.any(xy<0) or np.any(xy>[WIDTH, HEIGHT]):
        raise ValueError("Observations must be finite field coordinates in mm")
    if not len(xy):
        view = (1250 if team=="red" else 1750, 1000)
        return [navigation("search", pos, view, opponent, xy, cfg)]
    own_val, opp_val = value_arrays(pieces, team)
    enemy = OTHER[team]
    old_own = in_goal(*xy.T, team)
    old_opp = in_goal(*xy.T, enemy)
    if mode=="raid" and np.sum(opp_val*old_opp)<.1:
        # This explicitly tests the user's opening trip to an initially empty opponent goal.
        return [navigation("raid_empty", pos, (goal_x(enemy)+200,1000), opponent, xy, cfg)]
    other_dist = distance_to_goal(*xy.T, enemy)
    our_dist = distance_to_goal(*xy.T, team)
    candidates = []
    for (axis, sign), rows in make_candidates(xy, team, mode, cfg).items():
        u, v = sign*xy[:,axis], xy[:,1-axis]
        half = (cfg.car_width,cfg.car_height)[axis]/2
        face = (cfg.car_height,cfg.car_width)[axis]/2
        lanes, starts, ends = np.array([r[1:] for r in rows]).T[:,:,None]
        cross = np.abs(v-lanes)
        base = ends+half+R
        hit = (cross <= face+R) & (u >= starts+half-4) & (u <= base)
        # Rows of disks in front of each contact compress; discount glancing/rim contacts.
        sideways = np.abs(v[:,None]-v)
        earlier = u[:,None] < u
        overlap = np.sqrt(np.maximum(0.,(2*R)**2-sideways**2))
        offsets = hit.astype(float) @ (overlap*earlier) * .73
        # A pushed disk can reach another disk just beyond the face stroke.
        chain = (cross <= face+R*1.8) & (u>=base) & (u<=base+offsets) & (offsets>0)
        touched = hit | chain
        predicted = np.where(touched, np.maximum(u, base+offsets), u)
        new_long = np.clip(sign*predicted,R,(WIDTH, HEIGHT)[axis]-R)
        xnew, ynew = (new_long, np.broadcast_to(v,new_long.shape)) if axis==0 else (np.broadcast_to(v,new_long.shape),new_long)
        weight = np.where(chain,.55,np.clip((face+R+1-cross)/R,.20,1.))
        own_d = ((in_goal(xnew,ynew,team).astype(float)-old_own)*weight) @ own_val
        opp_d = ((in_goal(xnew,ynew,enemy).astype(float)-old_opp)*weight) @ opp_val
        our_progress = ((our_dist-distance_to_goal(xnew,ynew,team))*weight) @ own_val / 1250.
        their_progress = ((other_dist-distance_to_goal(xnew,ynew,enemy))*weight) @ opp_val / 1250.
        progress = .34*our_progress - .14*their_progress
        raw_gain = own_d-opp_d+progress
        if golden:
            # One legal score ends extra time, even a pawn. Favor multiple scoring chances.
            own_chances = ((in_goal(xnew,ynew,team) & ~old_own)*weight) @ np.minimum(1,own_val)
            opp_chances = ((in_goal(xnew,ynew,enemy) & ~old_opp)*weight) @ np.minimum(1,opp_val)
            raw_gain = 4*np.sqrt(own_chances)-4*np.sqrt(opp_chances)+.2*progress
        for i, (action,lane,start,end) in enumerate(rows):
            ids = np.flatnonzero(touched[i])
            if not len(ids):
                continue
            if action=="clear" and opp_d[i]>-.05:
                continue
            a = (sign*start,lane) if axis==0 else (lane,sign*start)
            b = (sign*end,lane) if axis==0 else (lane,sign*end)
            if opponent is not None:
                lo = (opponent[0]-cfg.car_width-10, opponent[1]-cfg.car_height-10)
                hi = (opponent[0]+cfg.car_width+10, opponent[1]+cfg.car_height+10)
                if segment_intersects_box(a,b,lo,hi):
                    continue
            gain = float(raw_gain[i])
            if action in ("scatter","edge"):
                gain = np.sum(touched[i]*weight[i]) + .25*gain
            if gain<=.015:
                continue
            eta = .45+(math.dist(pos,a)+(end-start)*1.2)/cfg.max_speed
            if eta>remaining+.35:
                continue
            candidates.append((gain/(eta+.65), gain, action, a, b, ids,
                               float(own_d[i]),float(opp_d[i]),eta))
    candidates.sort(key=lambda item:-item[0])
    output = []
    # Expensive approach routing is reserved for promising strokes.
    for _,gain,action,a,b,ids,d1,d2,eta0 in candidates[:max(7,top*3)]:
        path = path_to(pos,a,opponent,xy,cfg,approach_axis=int(a[0]==b[0]))
        if path is None:
            continue
        eta = eta0+(path[1]-math.dist(pos,a))/cfg.max_speed
        if eta>remaining+.35:
            continue
        # Reaching the rear face through other disks makes the prediction unreliable.
        utility = gain / (eta+.65 + path[2]*.65)
        output.append(dict(action=action, route=path[3]+[list(b)], push_start=list(a),
                           push_end=list(b), piece_ids=[attr(pieces[k],"id") for k in ids],
                           expected_own_delta=round(d1,3), expected_opp_delta=round(d2,3),
                           utility=round(utility,3), eta_s=round(eta,2), approach_crossings=int(path[2])))
    if not output:
        return [idle(pos)]
    return sorted(output,key=lambda p:-p["utility"])[:top]


def preview_opening(pieces, team, pos, opponent, cfg, remaining):
    """Refine a short geometric shortlist once at opening using the static-opponent model."""
    from sweep_rollout import rollout
    scene = []
    for piece in pieces:
        if not attr(piece,"grounded",True):
            continue
        entry = {key:attr(piece,key) for key in ("id","team","kind","x","y")}
        for key in ("team_confidence","kind_confidence","confidence"):
            val=attr(piece,key)
            if val is not None:
                entry[key]=val
        scene.append(entry)
    candidates=rank_sweeps(scene,team,pos,opponent,cfg,remaining,"adaptive",3)
    if not candidates[0]["push_start"]:
        return candidates[0]
    for plan in candidates:
        sim=rollout(scene,team,pos,opponent,plan,cfg,remaining)
        plan["rollout"]=sim
    def priority(plan):
        sim=plan["rollout"]
        return (sim["margin_delta"],sim["own_progress_point_mm"],-sim["seconds"])
    best=max(candidates,key=priority)
    return best if best["rollout"]["margin_delta"]>=0 else idle(pos)


class Controller:
    """Receding, waypoint-following controller. Opening intervention lasts at most one stroke."""
    def __init__(self, team, policy="adaptive", golden=False):
        if policy not in POLICIES or team not in OTHER:
            raise ValueError("Unknown team or policy")
        self.team, self.policy, self.golden = team, policy, golden
        self.plan = None
        self.opened = False
        self.waypoint = 0
        self.started = 0.
        self.replan_at = 0.
        self.motion_pos = None
        self.motion_time = 0.
        self.first_action = None

    def control(self, world):
        now, cfg = world.time, world.config
        car = world.cars[self.team]
        pos = car.x, car.y
        other = world.cars.get(OTHER[self.team])
        opp = None if other is None else (other.x, other.y)
        speed = cfg.max_speed
        golden = self.golden or getattr(world,"golden",False)
        remaining = (60. if golden else 120.) - now
        if self.plan and self.plan["action"]=="search" and len(world.pieces):
            self.plan = None
        if self.plan and now>=self.replan_at:
            self.plan = None
        if self.plan and now-self.motion_time>1.4:
            if math.dist(self.motion_pos,pos)<30:
                self.plan = None
            self.motion_time, self.motion_pos = now,pos
        if self.plan:
            route = self.plan["route"]
            while self.waypoint < len(route) and math.dist(pos,route[self.waypoint])<30:
                self.waypoint+=1
            if self.waypoint==len(route):
                if self.plan["action"] not in ("observe","search"):
                    self.plan=None
                else:
                    return (0.,0.)
        if self.plan is None:
            mode = self.policy if not self.opened else "adaptive"
            if (not self.opened and mode=="adaptive" and opp is not None and
                    len(world.pieces) and not golden):
                self.plan=preview_opening(world.pieces,self.team,pos,opp,cfg,remaining)
            else:
                self.plan = rank_sweeps(world.pieces,self.team,pos,opp,cfg,remaining,mode,1,golden)[0]
            act = self.plan["action"]
            if act!="search":
                self.opened=True
                if self.first_action is None:
                    self.first_action = act
            self.waypoint,self.started,self.motion_time,self.motion_pos=0,now,now,pos
            self.replan_at = now+(.8 if act=="observe" else max(2.,self.plan["eta_s"]*1.8+.6))
        waypoint = self.plan["route"][self.waypoint]
        dx, dy = waypoint[0]-pos[0], waypoint[1]-pos[1]
        dist = math.hypot(dx,dy)
        if dist<1.:
            return (0.,0.)
        # Stop before conflicting paths. Replan from the latest opponent pose next tick.
        if opp is not None:
            lead = min(1., speed*.25/dist)
            predicted = pos[0]+dx*lead,pos[1]+dy*lead
            dx0,dy0 = pos[0]-opp[0],pos[1]-opp[1]
            if (abs(predicted[0]-opp[0])<cfg.car_width+3 and
                    abs(predicted[1]-opp[1])<cfg.car_height+3 and
                    math.dist(predicted,opp)<math.hypot(dx0,dy0)):
                # Leave the contested lane. A deterministic step away from the
                # opponent prevents both cars from freezing nose-to-nose.
                axis = 1 if abs(dx0)>abs(dy0) else 0
                delta = (dx0,dy0)[axis]
                side = math.copysign(1.,delta) if abs(delta)>10 else (1. if self.team=="red" else -1.)
                dims = WIDTH,HEIGHT
                halves = cfg.car_width/2,cfg.car_height/2
                target = list(pos)
                target[axis] = min(dims[axis]-halves[axis], max(halves[axis], pos[axis]+side*290))
                if abs(target[axis]-pos[axis])<90:
                    axis = 1-axis
                    side = math.copysign(1.,(dx0,dy0)[axis])
                    target[axis]=min(dims[axis]-halves[axis],max(halves[axis],pos[axis]+side*290))
                self.plan = dict(idle(pos), action="yield",route=[target], eta_s=.7)
                self.waypoint=0
                self.replan_at=now+.85
                return (0.,0.)
        step_time = getattr(cfg, "dt", .15)
        accel=getattr(cfg,"max_accel",1800.)
        braking_speed=math.sqrt(2*accel*max(dist-12.,1.))
        factor = min(speed,braking_speed,dist/max(.12,step_time))/dist
        return dx*factor,dy*factor


def main():
    ap = argparse.ArgumentParser(description="从已标定的场地毫米坐标生成四面推棋建议")
    ap.add_argument("scene",type=Path)
    ap.add_argument("--team",choices=OTHER,default="red")
    ap.add_argument("--robot",nargs=2,type=float,required=True,metavar=("X","Y"))
    ap.add_argument("--opponent",nargs=2,type=float,metavar=("X","Y"))
    ap.add_argument("--remaining",type=float,default=120.)
    ap.add_argument("--policy",choices=POLICIES,default="adaptive")
    ap.add_argument("--car-width",type=float,default=240.)
    ap.add_argument("--car-height",type=float,default=240.)
    ap.add_argument("--speed",type=float,default=650.)
    ap.add_argument("--golden",action="store_true")
    ap.add_argument("--top",type=int,default=3)
    args = ap.parse_args()
    packet = json.loads(args.scene.read_text(encoding="utf-8-sig"))
    if packet.get("units")!="mm" or packet.get("frame","field")!="field":
        ap.error("请先标定到场地坐标系（frame=field，units=mm，左上原点）")
    cfg = Settings(args.car_width,args.car_height,args.speed)
    if not (0<cfg.car_width<=300 and 0<cfg.car_height<=300 and cfg.max_speed>0 and args.top>0):
        ap.error("车体尺寸应在 (0,300] mm，速度和 top 必须为正")
    plans = rank_sweeps(packet["pieces"], args.team, args.robot, args.opponent, cfg,
                        args.remaining, args.policy, args.top, args.golden)
    print(json.dumps(dict(team=args.team, units="mm", candidates=plans),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
