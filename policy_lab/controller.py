"""Fixed-heading spatial endpoints, grid shortest paths and continuous broad-face strokes."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from arena import GOALS, HEIGHT, RADIUS, VALUES, WIDTH

OPENINGS = ("direct", "raid", "scatter", "wall")
EXPERIMENTAL_OPENINGS = ("stage",)


@lru_cache(maxsize=8)
def grid(half_x, half_y):
    xs = np.linspace(half_x, WIDTH-half_x, round((WIDTH-2*half_x)/100)+1)
    ys = np.linspace(half_y, HEIGHT-half_y, round((HEIGHT-2*half_y)/100)+1)
    nodes = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    ids = np.arange(len(nodes)).reshape(len(ys),len(xs))
    a = np.r_[ids[:,:-1].ravel(), ids[:-1,:].ravel()]
    b = np.r_[ids[:,1:].ravel(), ids[1:,:].ravel()]
    src, dst = np.r_[a,b], np.r_[b,a]
    lengths = np.linalg.norm(nodes[src]-nodes[dst],axis=1)
    return nodes, src, dst, lengths, cKDTree(nodes)


class RouteMap:
    """One single-source SciPy shortest-path map per real observation."""
    def __init__(self, position, opponent, xy, cfg):
        self.position = position
        hx, hy = cfg.car_width/2, cfg.car_height/2
        nodes,src,dst,lengths,self.tree = grid(hx,hy)
        self.nodes = nodes
        cost = np.ones(len(nodes))
        if len(xy):
            # Inflated soft disks protect the selected row during approach.
            centers = cKDTree(xy / [hx+RADIUS, hy+RADIUS])
            near = centers.query(nodes / [hx+RADIUS, hy+RADIUS], p=np.inf)[0]
            cost += 7 * (near < 1)
        valid = np.ones(len(src),bool)
        source = self.nearest(position)
        if opponent is not None:
            pad = np.array([2*hx,2*hy]) + 20
            # Check the whole axis-aligned edge against the expanded obstacle.
            lo = np.maximum(np.minimum(nodes[src],nodes[dst]),opponent-pad)
            hi = np.minimum(np.maximum(nodes[src],nodes[dst]),opponent+pad)
            forbidden = (lo<=hi).all(axis=1)
            valid &= ~forbidden
        graph = csr_matrix((lengths[valid]*(cost[src[valid]]+cost[dst[valid]])/2,
                            (src[valid],dst[valid])),shape=(len(nodes),len(nodes)))
        self.dist,self.previous = dijkstra(graph, indices=source, return_predecessors=True)
        self.source = source

    def nearest(self, xy):
        return int(self.tree.query(xy)[1])

    def path(self, target):
        node = self.nearest(target)
        if not np.isfinite(self.dist[node]):
            return None
        indices = [node]
        while node != self.source:
            node = int(self.previous[node])
            indices.append(node)
        indices.reverse()
        # Keep actual turn points; send continuous velocities between them.
        pts = self.nodes[indices].tolist()
        route = []
        for i,p in enumerate(pts):
            if i in (0,len(pts)-1) or not np.allclose(
                    np.subtract(pts[i+1],p),np.subtract(p,pts[i-1])):
                route.append(tuple(p))
        route.append(tuple(target))
        return route


@dataclass
class Stroke:
    action: str
    route: list
    start: tuple | None = None
    end: tuple | None = None
    piece_ids: tuple = ()


def scoring_weights(pieces, team):
    own, other = [], []
    for p in pieces:
        tc = getattr(p,"team_confidence",1.) if p.team in ("red","white") else 0.
        kc = getattr(p,"kind_confidence",1.) if p.kind in VALUES else 0.
        prob = .5 + (.5 if p.team==team else -.5)*tc
        value = kc*VALUES.get(p.kind,0)+(1-kc)*45/16
        own.append(prob*value)
        other.append((1-prob)*value)
    return np.array(own),np.array(other)


def goal_state(xy, team):
    lo_x,lo_y,hi_x,hi_y=GOALS[team]
    lo = np.array([lo_x+RADIUS,lo_y+RADIUS])
    hi = np.array([hi_x-RADIUS,hi_y-RADIUS])
    inside = ((xy>lo)&(xy<hi)).all(axis=1)
    distance = np.linalg.norm(np.maximum(np.maximum(lo-xy,0),xy-hi),axis=1)
    return inside, distance


def endpoint_candidates(xy, team, cfg, opening):
    """Distinct geometric translations. A disk projection is used only to rank lanes."""
    home_sign = -1 if team=="red" else 1
    home_x = 200 if team=="red" else 2800
    away_x = WIDTH-home_x
    dims = (WIDTH, HEIGHT)
    halves = (cfg.car_width/2,cfg.car_height/2)
    for axis,sgn in ((0,home_sign),(0,-home_sign),(1,-1),(1,1)):
        side_axis = 1-axis
        lanes = np.unique(np.clip(np.rint(xy[:,side_axis]/100)*100, halves[side_axis],
                                  dims[side_axis]-halves[side_axis]))
        for lane in lanes:
            # Keep all pieces opposite the flat span; the physics engine resolves edge contacts.
            broad = np.abs(xy[:,side_axis]-lane) <= halves[side_axis]+RADIUS*.5
            coords = xy[:,axis]*sgn
            if not np.any(broad):
                continue
            if opening in ("scatter","wall","stage"):
                if (opening in ("wall","stage") and axis!=1) or abs(lane-dims[side_axis]/2)>450:
                    continue
                if opening=="scatter":
                    dest = dims[axis]/2+sgn*530
                else:
                    # Target disk center; stage preserves space to approach from the wall.
                    clearance = (cfg.car_height+RADIUS+66.5 if opening=="stage" else RADIUS+10)
                    dest = clearance if sgn<0 else HEIGHT-clearance
                action = opening
            elif axis==0 and sgn==home_sign:
                action,dest = "return",home_x
            elif axis==0:
                # The fourth face can clear foreign disks from our occupied goal mouth.
                action,dest = "free_gate",home_x+sgn*450
            elif abs(lane-away_x)<=195:
                action,dest = "clear", (590 if sgn<0 else 1410)
            else:
                action,dest = "align",1000
            if opening=="direct" and (action!="return" or not 700 < lane <1300):
                continue
            end = float(np.clip(dest-sgn*(halves[axis]+RADIUS),halves[axis],
                                dims[axis]-halves[axis]))
            in_reach = broad & (coords < (end*sgn + halves[axis]+RADIUS-15))
            if not np.any(in_reach):
                continue
            # Take the entire strip from its far side, no heading rotation.
            nearest = coords[in_reach].min()
            start = float(np.clip(sgn*(nearest-halves[axis]-RADIUS-42),
                                  halves[axis],dims[axis]-halves[axis]))
            if (end-start)*sgn < 55:
                continue
            hit = in_reach & (coords >= start*sgn+halves[axis]-5)
            if not np.any(hit):
                continue
            a = (start,lane) if axis==0 else (lane,start)
            b = (end,lane) if axis==0 else (lane,end)
            yield action,a,b,hit,axis,sgn


def ranked_strokes(world, team, opening=None, top=12):
    if top < 1:
        raise ValueError("top must be positive")
    golden = bool(getattr(world,"golden",False))
    if golden:
        opening = None
    pieces = [p for p in world.pieces if getattr(p,"grounded",True)]
    cfg = world.config
    own = world.cars[team]
    pos = np.array([own.x,own.y])
    other = "white" if team=="red" else "red"
    enemy = world.cars.get(other)
    opp = None if enemy is None else np.array([enemy.x,enemy.y])
    xy = np.array([(p.x,p.y) for p in pieces],float).reshape(-1,2)
    graph = RouteMap(pos,opp,xy,cfg)
    def move(name,target):
        return Stroke(name,graph.path(target) or [])
    if opening=="raid":
        return [move("visit_opponent_goal",(2800 if team=="red" else 200,1000))]
    if not pieces:
        return [move("search",(1340 if team=="red" else 1660,1000))]
    values, enemy_values = scoring_weights(pieces,team)
    prob_own = values/(values+enemy_values) if golden else None
    start_own,dist_own = goal_state(xy,team)
    start_opp,dist_opp = goal_state(xy,other)
    ranked = []
    remaining = world.limit-world.time
    half = (cfg.car_width/2,cfg.car_height/2)
    for action,a,b,hit,axis,sgn in endpoint_candidates(xy,team,cfg,opening):
        cost = graph.dist[graph.nearest(a)]
        if not np.isfinite(cost):
            continue
        if opp is not None:
            low=np.minimum(a,b)-np.array(half)*2-15
            high=np.maximum(a,b)+np.array(half)*2+15
            if ((opp>=low)&(opp<=high)).all():
                continue
        nxt = xy.copy()
        nxt[hit,axis] = b[axis]+sgn*(half[axis]+RADIUS)
        end_own,next_own = goal_state(nxt,team)
        end_opp,next_opp = goal_state(nxt,other)
        margin = values @ (end_own*1-start_own) - enemy_values @ (end_opp*1-start_opp)
        if action=="clear" and not np.any(start_opp & hit & (enemy_values>0)):
            continue
        # Geometric distance progress is the shaped pushing reward used in
        # spatial-action-maps. Scale by field width so scoring stays dominant.
        progress=(values@(dist_own-next_own)-enemy_values@(dist_opp-next_opp))/WIDTH
        if action=="free_gate":
            # Gate occupancy matters only when our unscored pieces still need the opening.
            foreign_inside=(enemy_values>values)&start_own&hit
            if not np.any(foreign_inside) or not np.any((values>enemy_values)&~start_own):
                continue
            freed=np.count_nonzero(foreign_inside & ~end_own)
            gain=margin + freed*(2*RADIUS)/(GOALS[team][3]-GOALS[team][1])
        elif action in ("scatter","wall","stage"):
            gain = np.count_nonzero(hit)
        else:
            gain = margin+progress
        eta=(cost+math.dist(a,b))/cfg.max_speed+.4
        if math.dist(pos,a)/cfg.max_speed+math.dist(a,b)/cfg.max_speed>remaining:
            continue
        tier = 0
        if golden:
            if action in ("clear","free_gate"):
                continue
            # Probability of >=1 friendly disk newly inside. The independence
            # approximation applies to unknown team labels, not contact physics.
            first_own = 1.-np.prod(1.-prob_own[end_own & ~start_own])
            first_opp = 1.-np.prod(prob_own[end_opp & ~start_opp])
            tier = int(first_own > first_opp)
            if tier:
                gain = first_own-first_opp
            else:
                gain = (prob_own@(dist_own-next_own) - (1-prob_own)@(dist_opp-next_opp))/WIDTH - first_opp
        utility=gain/eta
        if utility>0.:
            ranked.append((tier,utility,action,a,b,tuple(p.id for p,h in zip(pieces,hit) if h)))
    if ranked:
        ranked.sort(key=lambda item:(-item[0],-item[1]))
        return [Stroke(action,graph.path(a)+[b],a,b,ids) for _,_,action,a,b,ids in ranked[:top]]
    if opp is not None and np.all(np.abs(opp-pos)<np.array(half)*2+125):
        # Escape along the perpendicular face instead of pressing the other car.
        dx,dy=pos-opp
        axis=1 if abs(dx)>abs(dy) else 0
        shift=(dx,dy)[axis]
        sign=math.copysign(1,shift) if abs(shift)>5 else (1 if team=="red" else -1)
        target=pos.copy()
        target[axis]=np.clip(pos[axis]+sign*310,half[axis],(WIDTH,HEIGHT)[axis]-half[axis])
        if abs(target[axis]-pos[axis])>60:
            return [Stroke("yield",[tuple(target)])]
    return [Stroke("wait",[])]


def pick(world, team, opening=None):
    return ranked_strokes(world,team,opening,1)[0]


class Controller:
    def __init__(self, team, opening="direct"):
        if team not in ("red","white") or opening not in OPENINGS+EXPERIMENTAL_OPENINGS:
            raise ValueError("invalid team or opening")
        self.team,self.opening=team,opening
        self.opened=False
        self.plan=None
        self.index=0
        self.deadline=0.
        self.check_time=0.
        self.check_pos=(0.,0.)
        self.first_action=None

    def control(self, world):
        now,cfg=world.time,world.config
        car=world.cars[self.team]
        pos=np.array([car.x,car.y])
        if self.plan is not None and self.plan.action=="search" and world.pieces:
            self.plan=None
        if now>=self.deadline:
            self.plan=None
        if self.plan and now-self.check_time>=1.4:
            if math.dist(pos,self.check_pos)<38:
                self.plan=None
            self.check_time,self.check_pos=now,pos
        if self.plan:
            while self.index<len(self.plan.route) and math.dist(pos,self.plan.route[self.index])<32:
                self.index+=1
            if self.index==len(self.plan.route):
                if self.plan.action=="wait":
                    return 0.,0.
                self.plan=None
        if self.plan is None:
            self.plan=pick(world,self.team,None if self.opened else self.opening)
            if self.plan.action not in ("search","wait","yield"):
                self.opened=True
                if self.first_action is None:
                    self.first_action=self.plan.action
            self.index=0
            self.check_time,self.check_pos=now,pos
            vertices=[pos]+self.plan.route
            length=sum(math.dist(a,b) for a,b in zip(vertices,vertices[1:]))
            self.deadline=now+(.85 if not length else 2.0+2.0*length/cfg.max_speed)
        if not self.plan.route:
            return 0.,0.
        target=np.array(self.plan.route[self.index])
        delta=target-pos
        dist=np.linalg.norm(delta)
        if dist<1:
            return 0.,0.
        speed=min(cfg.max_speed,math.sqrt(2*cfg.max_accel*max(dist-10,1)),dist/cfg.dt)
        other=world.cars.get("white" if self.team=="red" else "red")
        if other is not None:
            off=pos-[other.x,other.y]
            project=off+delta/dist*min(dist,speed*.25)
            if (abs(project[0])<cfg.car_width+8 and abs(project[1])<cfg.car_height+8
                    and np.linalg.norm(project)<np.linalg.norm(off)):
                self.plan=None
                return 0.,0.
        return tuple(delta*(speed/dist))
