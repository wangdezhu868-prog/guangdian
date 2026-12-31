"""Opponent-oriented endgame tactics for flat four-sided cars. Distances are mm.

The control interface receives only a team's observation. All swept objects slide
under the match engine; the estimates here select targets, not adjudicate goals.
"""
from collections import Counter
import math

import numpy as np

from arena import GOALS, HEIGHT, RADIUS, WIDTH
from policy_lab.controller import (Controller as BaselineController, OPENINGS,
                                   EXPERIMENTAL_OPENINGS, RouteMap, Stroke,
                                   goal_state, ranked_strokes, scoring_weights)

TACTICS = ("poach", "intercept", "sweep", "lock")
BASELINES = OPENINGS + EXPERIMENTAL_OPENINGS
GOAL_MEMORY_S = 18.0


def make_controller(team, policy):
    if policy in TACTICS:
        return TacticalController(team, policy)
    if policy in BASELINES:
        return BaselineController(team, policy)
    raise ValueError(f"Unknown policy {policy!r}")


def _center(robot):
    return np.array([robot.x, robot.y], dtype=float)


def _route_length(pos, route):
    return sum(math.dist(a,b) for a,b in zip([pos]+route, route))


class TacticalController:
    def __init__(self, team, policy):
        if team not in ("red","white") or policy not in TACTICS:
            raise ValueError("Invalid team or policy")
        self.team,self.policy=team,policy
        self.other="white" if team=="red" else "red"
        self.goal_values={t:0. for t in ("red","white")}
        self.last_goal_view={t:-math.inf for t in ("red","white")}
        self.estimated_margin=0.
        self.last_observation=-math.inf
        self.scouted_at=-math.inf
        self.scan_index=0
        self.next_scan_check=0.
        self.plan=None
        self.index=0
        self.deadline=0.
        self.check_time=0.
        self.check_pos=(0.,0.)
        self.first_action=None
        self.decisions=Counter()
        self.completed=Counter()
        self._last_mode=None

    def observe(self, world):
        """Update coarse score memory without planning. Safe twice at the same instant."""
        now=world.time
        if self.last_observation==now:
            return
        self.last_observation=now
        robot=world.cars[self.team]
        scores={"red":0.,"white":0.}
        for p in world.pieces:
            if not getattr(p,"grounded",True) or p.team not in scores:
                continue
            l,t,r,b=GOALS[p.team]
            if l+RADIUS<p.x<r-RADIUS and t+RADIUS<p.y<b-RADIUS:
                confidence=getattr(p,"team_confidence",1.)
                if confidence<.55:
                    continue
                own,_=scoring_weights([p],p.team)
                scores[p.team]+=float(own[0])
        for side in scores:
            l,top,r,b=GOALS[side]
            near=math.hypot(robot.x-(l+r)/2,robot.y-(top+b)/2)<760
            if near or scores[side]>0:
                self.goal_values[side]=scores[side]
                self.last_goal_view[side]=now
            elif now-self.last_goal_view[side]>GOAL_MEMORY_S:
                self.goal_values[side]=0.
        self.estimated_margin=self.goal_values[self.team]-self.goal_values[self.other]

    def _mode(self, world):
        if getattr(world,"golden",False):
            return "golden"
        if self.policy=="lock":
            if self.estimated_margin>=.75:
                return "freeze"
            if self.estimated_margin<=-.75:
                return "recover"
            return "attack"
        return self.policy

    def _attack(self,world):
        return ranked_strokes(world,self.team,top=1)[0]

    def _side_stroke(self,world,kind):
        """Rank parallel y sweeps. Clear only scored enemy pieces; freeze future value."""
        pieces=[p for p in world.pieces if getattr(p,"grounded",True)]
        if not pieces:
            return None
        cfg=world.config
        pos=_center(world.cars[self.team])
        other=world.cars.get(self.other)
        opp=_center(other) if other else None
        xy=np.array([(p.x,p.y) for p in pieces])
        own,enemy=scoring_weights(pieces,self.team)
        home,_=goal_state(xy,self.team)
        away,distance=goal_state(xy,self.other)
        # Exclude a foreign disk inside our goal from the "our score" veto.
        protected=home & (own>enemy)
        loose=np.minimum(xy[:,1],HEIGHT-xy[:,1]) > RADIUS+55
        center_field=(xy[:,0] >= 500)&(xy[:,0] <= WIDTH-500)
        aligned=(xy[:,1]>GOALS[self.other][1]+RADIUS)&(xy[:,1]<GOALS[self.other][3]-RADIUS)
        if kind=="clear_goal":
            eligible=away&(enemy>own)
        elif kind=="intercept_lane":
            eligible=center_field&aligned&(enemy>own)&(enemy>=2.5)
        elif kind=="freeze_enemy":
            eligible=loose&~away&(enemy>own)
        else:
            eligible=loose
        if not np.any(eligible):
            return None
        graph=RouteMap(pos,opp,xy,cfg)
        lanes=np.unique(np.clip(np.rint(xy[eligible,0]/90)*90,cfg.car_width/2,WIDTH-cfg.car_width/2))
        best_score,best=0.,None
        for lane in lanes:
            broad=np.abs(xy[:,0]-lane)<=cfg.car_width/2+RADIUS*.5
            targets=broad&eligible
            if not targets.any():
                continue
            for sign in (-1,1):
                # Pull no object out from the opposite wall: drive to the back of the targets.
                rear=float((sign*xy[targets,1]).min())
                start=float(np.clip(sign*(rear-cfg.car_height/2-RADIUS-42),
                                    cfg.car_height/2, HEIGHT-cfg.car_height/2))
                if kind in ("clear_goal","intercept_lane"):
                    boundary=GOALS[self.other][1] if sign<0 else GOALS[self.other][3]
                    desired=boundary+sign*(RADIUS+95)
                else:
                    desired=RADIUS+10 if sign<0 else HEIGHT-RADIUS-10
                end=desired-sign*(cfg.car_height/2+RADIUS)
                a,b=(float(lane),start),(float(lane),end)
                travel=sign*(end-start)
                if travel<45:
                    continue
                hit=broad&(sign*xy[:,1]>=sign*start+cfg.car_height/2-6)&(sign*xy[:,1]<sign*desired-12)
                target_hit=hit&eligible
                if not target_hit.any() or np.any(hit&protected):
                    continue
                if opp is not None:
                    delta=np.array([cfg.car_width,cfg.car_height])+20
                    if np.all(opp>=np.minimum(a,b)-delta) and np.all(opp<=np.maximum(a,b)+delta):
                        continue
                approach=float(graph.dist[graph.nearest(a)])
                if not np.isfinite(approach):
                    continue
                eta=(approach+travel)/cfg.max_speed+.45
                if (math.dist(pos,a)+travel)/cfg.max_speed > world.limit-world.time:
                    continue
                if kind=="clear_goal":
                    gain=enemy[target_hit].sum()
                elif kind=="sweep_edge":
                    # Reward newly locked disks only; remaining disks by the other wall
                    # must not attract a return sweep that unlocks nothing.
                    gain=np.count_nonzero(target_hit)
                else:
                    enemy_risk=np.maximum(0.,1-distance/WIDTH)
                    gain=(enemy[target_hit]*enemy_risk[target_hit]).sum()-own[hit].sum()
                utility=gain/eta
                if utility>best_score:
                    best_score=utility
                    best=(a,b,tuple(p.id for p,h in zip(pieces,hit) if h))
        if best:
            a,b,ids=best
            return Stroke(kind,graph.path(a)+[b],a,b,ids)
        return None

    def _go_scout(self,world):
        cfg=world.config
        pos=_center(world.cars[self.team])
        other=world.cars.get(self.other)
        opponent=_center(other) if other else None
        xy=np.array([(p.x,p.y) for p in world.pieces],float).reshape(-1,2)
        graph=RouteMap(pos,opponent,xy,cfg)
        gx=(GOALS[self.other][0]+GOALS[self.other][2])/2
        # Observe from the flank. Never navigate towards an opposing vehicle.
        targets=[(gx,y) for y in (530.,1470.)]
        for pt in sorted(targets,key=lambda v:graph.dist[graph.nearest(v)]):
            if opponent is not None and np.all(np.abs(pt-opponent)<[cfg.car_width+25,cfg.car_height+25]):
                continue
            path=graph.path(pt)
            if path and _route_length(pos,path)/cfg.max_speed+.6<world.limit-world.time:
                self.scouted_at=world.time
                return Stroke("scout_goal",path)
        return None

    def _patrol(self,world):
        cfg=world.config
        pos=_center(world.cars[self.team])
        other=world.cars.get(self.other)
        opp=_center(other) if other else None
        xy=np.array([(p.x,p.y) for p in world.pieces],float).reshape(-1,2)
        graph=RouteMap(pos,opp,xy,cfg)
        waypoints=[(810,620),(2160,620),(2160,1380),(810,1380)]
        if self.team=="white":
            waypoints.reverse()
        for _ in waypoints:
            pt=waypoints[self.scan_index%len(waypoints)]
            self.scan_index+=1
            if math.dist(pos,pt)<150:
                continue
            route=graph.path(pt)
            if route and _route_length(pos,route)/cfg.max_speed < world.limit-world.time:
                return Stroke("scan_field",route)
        return Stroke("wait",[])

    def _choose(self,world,mode):
        if mode=="golden" or mode=="attack":
            return self._attack(world)
        if mode in ("poach","recover"):
            clear=self._side_stroke(world,"clear_goal")
            if clear:
                return clear
            age=world.time-self.last_goal_view[self.other]
            inspect=(mode=="poach" and age>GOAL_MEMORY_S) or (mode=="recover" and self.goal_values[self.other]>0 and age>2.)
            if inspect and world.time-self.scouted_at>12:
                scout=self._go_scout(world)
                if scout:
                    return scout
            return self._attack(world)
        if mode=="intercept":
            return self._side_stroke(world,"intercept_lane") or self._attack(world)
        if mode=="freeze":
            return self._side_stroke(world,"freeze_enemy") or self._attack(world)
        if mode=="sweep":
            sweep=self._side_stroke(world,"sweep_edge")
            if sweep:
                return sweep
            # Scan the rest of the field instead of waiting beside already locked pieces.
            return self._patrol(world)
        raise RuntimeError("Unknown tactical state")

    def _set_plan(self,world,plan,pos):
        self.plan=plan
        self.index=0
        self.check_pos,self.check_time=pos,world.time
        length=_route_length(pos,plan.route)
        self.deadline=world.time+(.85 if not length else 2.+2.*length/world.config.max_speed)
        self.decisions[plan.action]+=1
        if self.first_action is None and plan.action not in ("wait","yield","search"):
            self.first_action=plan.action

    def control(self,world):
        self.observe(world)
        now,cfg=world.time,world.config
        pos=_center(world.cars[self.team])
        mode=self._mode(world)
        if mode!=self._last_mode:
            self.plan=None
        self._last_mode=mode
        if self.plan and self.plan.action=="search" and world.pieces:
            self.plan=None
        # Check again when new evidence of a scored object arrives during an inspection trip.
        if self.plan and self.plan.action=="scout_goal" and self.goal_values[self.other]>.5:
            new_plan=self._side_stroke(world,"clear_goal")
            if new_plan:
                self._set_plan(world,new_plan,pos)
        if self.plan and self.plan.action=="scan_field" and now>=self.next_scan_check:
            self.next_scan_check=now+.75
            sweep=self._side_stroke(world,"sweep_edge")
            if sweep:
                self._set_plan(world,sweep,pos)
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
                self.completed[self.plan.action]+=1
                self.plan=None
        if self.plan is None:
            self._set_plan(world,self._choose(world,mode),pos)
        if not self.plan.route:
            return 0.,0.
        delta=np.array(self.plan.route[self.index])-pos
        dist=np.linalg.norm(delta)
        if dist<1:
            return 0.,0.
        speed=min(cfg.max_speed,math.sqrt(2*cfg.max_accel*max(dist-10,1)),dist/cfg.dt)
        enemy=world.cars.get(self.other)
        if enemy is not None:
            separation=pos-_center(enemy)
            projected=separation+delta/dist*min(dist,speed*.25)
            if np.all(np.abs(projected)<[cfg.car_width+8,cfg.car_height+8]) and np.linalg.norm(projected)<np.linalg.norm(separation):
                self.plan=None
                return 0.,0.
        return tuple(delta*(speed/dist))
