"""Bounded simultaneous-action search from local chess observations (mm, seconds)."""
from dataclasses import replace
import math
import time

import numpy as np

from arena import Car, HEIGHT, Piece, RADIUS, WIDTH
from contact_model import Arena, Config
from policy_lab.controller import Stroke, goal_state, ranked_strokes, scoring_weights
from win_lab.tactics import TacticalController


MODES = ("geometry", "mean", "minimax")
MAX_DISKS = 32
HORIZON = 5.4
STEP = .18
MAX_ACTIONS = 3
MAX_REPLIES = 2


def coordinates(pieces):
    return np.array([(p.x, p.y) for p in pieces], dtype=float).reshape(-1, 2)


def position(car):
    return (float(car.x), float(car.y))


def bounded_pieces(view, team):
    """Discard stale excess tracks by distance without looking at their true values."""
    px, py = position(view.cars[team])
    known = [p for p in view.pieces if getattr(p, "grounded", True)]
    return sorted(known, key=lambda p: ((p.x-px)**2+(p.y-py)**2, p.id))[:MAX_DISKS]


def utility(xy, team, other, own_weights, opp_weights, cfg, remaining):
    """Soft continuation value plus expected strict goal margin. Unknowns keep their priors."""
    home, d_home = goal_state(xy, team)
    away, d_away = goal_state(xy, other)
    # A disk close to either long wall has a harder next straight return.
    long_gap = np.minimum(xy[:, 1], HEIGHT-xy[:, 1])-RADIUS
    access = .35 + .65*np.clip(long_gap/cfg.car_height, 0., 1.)
    own_future = np.exp(-d_home/650.)*access*(~home)
    opp_future = np.exp(-d_away/650.)*access*(~away)
    continuation = .50*min(1., max(0., remaining)/8.)
    return float(own_weights @ (home+continuation*own_future)
                 - opp_weights @ (away+continuation*opp_future))


def signature(stroke):
    return tuple((round(float(x)), round(float(y))) for x, y in stroke.route)


def candidates(view, team, planner, *, response=False):
    direct=ranked_strokes(view,team,"direct",1)[0]
    if direct.start is None:
        direct=ranked_strokes(view,team,top=1)[0]
    clear=planner._side_stroke(view,"clear_goal")
    intercept=clear or planner._side_stroke(view,"intercept_lane")
    freeze=planner._side_stroke(view,"freeze_enemy")
    proposals=[direct,intercept,freeze]
    limit=MAX_REPLIES if response else MAX_ACTIONS
    result=[]
    for item in proposals:
        if item is not None and item.start is not None and signature(item) not in {signature(x) for x in result}:
            result.append(item)
            if len(result)==limit:
                break
    if len(result)<limit:
        result.append(Stroke("hold",[]))
    return result


def geometric_value(plan, xy, pieces, base, cfg):
    if plan.start is None:
        return base(xy)
    after=xy.copy()
    axis=int(plan.start[0]==plan.end[0])
    sign=math.copysign(1.,plan.end[axis]-plan.start[axis])
    radius=(cfg.car_width,cfg.car_height)[axis]/2+RADIUS
    ids=set(plan.piece_ids)
    mask=[p.id in ids for p in pieces]
    destination=np.clip(plan.end[axis]+sign*radius,RADIUS,(WIDTH,HEIGHT)[axis]-RADIUS)
    after[mask,axis]=destination
    return base(after)


class BeliefRollout:
    """Rebuild each branch from observations. No true board, score, IDs, or velocities are used."""
    def __init__(self, view, team, pieces):
        cfg=view.config
        if not isinstance(cfg,Config):
            raise TypeError("Search requires the flat-car Pymunk Config")
        self.team=team
        self.other="white" if team=="red" else "red"
        self.config=replace(cfg, physics_hz=60,solver_iterations=12,dt=STEP)
        self.initial=coordinates(pieces)
        self.poses={key:position(view.cars[key]) for key in (team,self.other)}
        self.seconds=min(HORIZON,view.limit-view.time)
        # Arena's constructor normally deals a board. Replace the entire board
        # and both bodies before running a single transition in any branch.
        self.world=Arena(seed=0,config=self.config)
        self.world.pieces=[Piece(i,team,"pawn",x,y) for i,(x,y) in enumerate(self.initial)]

    def _reset(self):
        a=self.world
        for p,(x,y) in zip(a.pieces,self.initial):
            p.x,p.y=float(x),float(y)
        a.cars={key:Car(*pt) for key,pt in self.poses.items()}
        a.time=0.
        a.resets=0
        a._mutual_stall=0.
        a.rebuild()

    def follow(self, team, route, index, dt):
        a=self.world
        car=a.cars[team]
        cfg=self.config
        while index<len(route) and math.dist(position(car),route[index])<32:
            index+=1
        if index==len(route):
            return (0.,0.),index
        dx,dy=route[index][0]-car.x,route[index][1]-car.y
        d=math.hypot(dx,dy)
        speed=min(cfg.max_speed,math.sqrt(2*cfg.max_accel*max(d-10,1.)),d/dt)
        opp=a.cars["white" if team=="red" else "red"]
        ox,oy=car.x-opp.x,car.y-opp.y
        mx,my=dx/d*min(d,speed*.25),dy/d*min(d,speed*.25)
        if (abs(ox+mx)<cfg.car_width+8 and abs(oy+my)<cfg.car_height+8
                and math.hypot(ox+mx,oy+my)<math.hypot(ox,oy)):
            return (0.,0.),index
        return (dx*speed/d,dy*speed/d),index

    def advance(self, our, theirs):
        self._reset()
        routes={self.team:our.route,self.other:theirs.route}
        index={"red":0,"white":0}
        # Integer bound also keeps tiny floating residuals from adding a transition.
        for i in range(math.ceil(self.seconds/STEP-1e-9)):
            dt=min(STEP,self.seconds-i*STEP)
            red,index["red"]=self.follow("red",routes["red"],index["red"],dt)
            white,index["white"]=self.follow("white",routes["white"],index["white"],dt)
            self.world.step(red,white,dt)
        return coordinates(self.world.pieces)


def reduce_matrix(matrix, mode):
    if mode=="mean":
        return matrix.mean(axis=1)
    if mode=="minimax":
        return matrix.min(axis=1)
    raise ValueError("Matrix reduction requires mean or minimax")


class SearchController(TacticalController):
    """At most one simultaneous lookahead when both cars are seen in each of two windows."""
    def __init__(self,team,mode="minimax"):
        if mode not in MODES:
            raise ValueError("Unknown search mode")
        super().__init__(team,"lock")
        self.mode=mode
        self.enemy_planner=TacticalController(self.other,"intercept")
        self.used_windows=set()
        self.last_search=None
        self.search_log=[]

    def _mode(self,world):
        return "golden" if getattr(world,"golden",False) else "common"

    def _window(self,view):
        if getattr(view,"golden",False) or self.other not in view.cars or len(view.pieces)<2:
            return None
        remaining=view.limit-view.time
        name="opening" if view.time<=40 else "ending" if 5.5<=remaining<=22. else None
        return name if name not in self.used_windows else None

    def decision(self, view, window="audit"):
        t0=time.perf_counter()
        if self.other not in view.cars:
            raise ValueError("No current opponent observation")
        pieces=bounded_pieces(view,self.team)
        # Only the caller's observations are used to form both candidate action sets.
        from types import SimpleNamespace
        local=SimpleNamespace(pieces=pieces,config=view.config,cars=view.cars,time=view.time,
                              limit=view.limit,golden=False)
        own=candidates(local,self.team,self)
        opp=candidates(local,self.other,self.enemy_planner,response=True)
        xy=coordinates(pieces)
        ow,ew=scoring_weights(pieces,self.team)
        remaining=max(0.,view.limit-view.time-HORIZON)
        def score(endpoints):
            return utility(endpoints,self.team,self.other,ow,ew,view.config,remaining)
        proxy=np.array([geometric_value(p,xy,pieces,score,view.config) for p in own])
        matrix=None
        values=proxy
        if self.mode!="geometry":
            simulator=BeliefRollout(local,self.team,pieces)
            matrix=np.array([[score(simulator.advance(p,q)) for q in opp] for p in own])
            values=reduce_matrix(matrix,self.mode)
        # Use the same geometry score for exact ties in both search variants.
        chosen=max(range(len(own)),key=lambda i:(values[i],proxy[i],-i))
        record=dict(window=window,time=round(view.time,2), observed=len(pieces), mode=self.mode,
                    own=[p.action for p in own], opponent=[p.action for p in opp],
                    matrix=None if matrix is None else matrix.round(4).tolist(),
                    geometry=proxy.round(4).tolist(),selected=own[chosen].action,
                    selected_index=chosen,geometry_index=int(np.argmax(proxy)),
                    branches=0 if matrix is None else int(matrix.size),
                    elapsed_ms=round((time.perf_counter()-t0)*1000.,2))
        self.last_search=record
        self.search_log.append(record)
        return own[chosen]

    def _choose(self,world,mode):
        window=self._window(world)
        if window:
            self.used_windows.add(window)
            selected=self.decision(world,window)
            # Existing follower's "wait" action uses a bounded observing interval.
            return Stroke("wait",[]) if selected.action=="hold" else selected
        return self._attack(world)

    def control(self,world):
        if self._window(world):
            self.plan=None
        return super().control(world)
