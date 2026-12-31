"""Learn which six existing push experts to use from local observations on CUDA.

Antithetic Gaussian evolution strategies, following Salimans et al. (2017).
Uses raw paired tournament points and Adam; the expert library and physics stay fixed.
https://github.com/openai/evolution-strategies-starter
https://arxiv.org/abs/1703.03864
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import warp as wp

from win_lab.device_arena import DeviceArena
from win_lab.device_policy import (CANDIDATES, POLICY_ID, DevicePolicy, _commit,
                                   _context, _follow, _propose)
from win_lab.live_device import LivePolicy
from win_lab import device_search as league

EXPERTS = ("direct", "poach", "intercept", "stage", "guard", "sweep")
FEATURES = ("bias", "elapsed_fraction", "own_goal_value", "other_goal_value",
            "central_density", "label_certainty", "opponent_home_threat",
            "own_nearness_to_other_goal", "remembered_local_margin")
# Starting model only. Rows match EXPERTS, columns match FEATURES. Each expert
# keeps the frozen DevicePolicy utility weights at their neutral setting.
INITIAL = (
    (0.65, 0.00, -0.30, 0.00, 0.40, 0.10, -0.25, 0.00, -0.25),
    (0.05, 0.30, -0.20, 2.00, -0.45, 0.10, -0.30, 0.55, -0.25),
    (0.05, 0.10, 0.00, 0.00, 0.20, 0.10, 1.45, 0.00, 0.00),
    (0.15,-0.65, 0.00, 0.00, 1.35,-0.10, 0.00,-0.10, 0.00),
    (-0.35,0.60, 0.60,-0.25,-0.30, 0.00, 0.80,-0.20, 1.10),
    (-0.35,0.50, 0.25, 0.10, 0.25,-0.35,-0.30, 0.80, 0.45),
)
TRAIN = ("direct", "intercept")
SELECT = ("direct", "intercept", "guard")
BLIND = ("direct", "intercept", "raid", "sweep")
SEEDS = (4100000,4200000,4300000)
GENERATIONS, PAIRS = 3,4
SIGMA, RATE = 0.55,0.22
DEVICE = "cuda:0"
OUT = Path(__file__).with_name("results")/"learned_gate"


@wp.func
def _slot(style:int):
    if style==0 or style==1 or style==2:
        return style
    if style==5:
        return 3
    if style==6:
        return 4
    if style==3:
        return 5
    return -1


@wp.func
def _expert(i:int):
    if i<3:
        return i
    if i==3:
        return 5
    if i==4:
        return 6
    return 3


@wp.kernel(enable_backward=False)
def _choose(cars:wp.array3d(dtype=float),context:wp.array3d(dtype=float),ticks:wp.array(dtype=int),
            due:wp.array2d(dtype=int),model_index:wp.array2d(dtype=int),
            models:wp.array3d(dtype=float),styles:wp.array2d(dtype=int),gold:int,
            features:wp.array3d(dtype=float)):
    w,t=wp.tid()
    m=model_index[w,t]
    if m<0 or due[w,t]==0:
        return
    # A single car's side-local, finite-lived memories. No opponent-private tracks,
    # physics state, final score or hidden pieces can enter this kernel.
    elapsed=float(ticks[w])*.005
    rival=wp.vec2(cars[w,t,2],cars[w,t,3])
    home=wp.vec2(200.+float(t)*2600.,1000.)
    threat=float(0.)
    if rival[0]>=0.:
        threat=wp.max(0.,1.-wp.length(rival-home)/1550.)
    features[w,t,0]=1.
    features[w,t,1]=wp.clamp(elapsed/120.,0.,1.)
    features[w,t,2]=wp.min(1.,context[w,t,6]/10.)
    features[w,t,3]=wp.min(1.,context[w,t,7]/10.)
    features[w,t,4]=wp.min(1.,context[w,t,3]/12.)
    features[w,t,5]=wp.where(context[w,t,1]>0.,1.-context[w,t,2],0.)
    features[w,t,6]=threat
    features[w,t,7]=wp.clamp(1.-context[w,t,4]/2700.,0.,1.)
    features[w,t,8]=wp.clamp(context[w,t,0]/10.,-1.,1.)
    if gold!=0:
        # All gate contestants use the same fixed first-goal expert in overtime.
        styles[w,t]=0
        return
    best=int(0)
    high=float(-1.e20)
    for e in range(6):
        score=float(0.)
        for k in range(9):
            score+=features[w,t,k]*models[m,e,k]
        if score>high:
            best=e
            high=score
    styles[w,t]=_expert(best)


@wp.kernel(enable_backward=False)
def _route_events(due:wp.array2d(dtype=int),acts:wp.array2d(dtype=int),proposed:wp.array2d(dtype=int),
                  gates:wp.array2d(dtype=int),expert:wp.array2d(dtype=int),last:wp.array2d(dtype=int),
                  stats:wp.array3d(dtype=int),switches:wp.array2d(dtype=int)):
    w,t=wp.tid()
    if due[w,t]==0:
        return
    previous=last[w,t]
    if acts[w,t]==11 or expert[w,t]<0:
        # Ignore waits and uncommitted fallbacks. Keep the published expert on
        # the last committed moving route, including when LivePolicy queries it.
        if gates[w,t]>=0:
            expert[w,t]=previous
            switches[w,t]=stats[w,t,42]
        return
    now=expert[w,t]
    if gates[w,t]>=0 and now!=proposed[w,t]:
        return
    s=_slot(now)
    if s>=0:
        stats[w,t,s]+=1
    if previous>=0 and previous!=now:
        old=_slot(previous)
        if old>=0 and s>=0:
            stats[w,t,6+old*6+s]+=1
        stats[w,t,42]+=1
    last[w,t]=now
    if gates[w,t]>=0:
        switches[w,t]=stats[w,t,42]


class GatePolicy(DevicePolicy):
    """Select an expert at the existing route-commit boundary, without changing its planner."""
    def __init__(self,styles,model_index,models):
        super().__init__(styles.shape[0],policy_ids=wp.clone(styles),device=DEVICE)
        self.model_index=model_index
        self.models=models
        self.gate_features=wp.zeros((self.n,2,9),dtype=float,device=self.dev)
        self.last_moving_expert=wp.full((self.n,2),-1,dtype=int,device=self.dev)
        self.route_stats=wp.zeros((self.n,2,43),dtype=int,device=self.dev)

    def reset(self):
        super().reset()
        if hasattr(self,"route_stats"):
            self.route_stats.zero_()
            self.last_moving_expert.fill_(-1)

    def control(self,cars,pieces,ticks,cmd,golden=False,active=None):
        live=self.all_active if active is None else active
        grid=(self.n,2)
        def launch(fn,dim,args):
            wp.launch(fn,dim,args,device=self.dev)
        launch(_context,grid,[cars,pieces,ticks,live,self.actions,self.phase,self.state,self.context,self.due])
        launch(_choose,grid,[cars,self.context,ticks,self.due,self.model_index,self.models,self.policy_ids,
                             int(golden),self.gate_features])
        launch(_propose,(*grid,CANDIDATES),[cars,pieces,ticks,self.due,self.policy_ids,self.weights,
               self.context,self.commits,int(golden),self.scores,self.options])
        launch(_commit,grid,[cars,ticks,self.due,self.scores,self.options,self.context,self.state,
               self.route,self.phase,self.expected_delta,self.actions,self.commits,self.switches,
               self.action_counts,self.transition_counts,self.expert_ids,self.expert_switches])
        launch(_route_events,grid,[self.due,self.actions,self.policy_ids,self.model_index,self.expert_ids,
                                   self.last_moving_expert,self.route_stats,self.expert_switches])
        launch(_follow,grid,[cars,ticks,live,self.state,self.route,self.phase,self.actions,self.commits,
               self.switches,self.action_counts,self.transition_counts,cmd])
        return cmd


class LiveGatePolicy(LivePolicy):
    """Same command() and reset() contract as LivePolicy; consumes field-frame camera tracks."""
    def __init__(self,team,model):
        spec=json.loads(Path(model).read_text(encoding="utf8"))
        if spec["features"]!=list(FEATURES) or spec["experts"]!=list(EXPERTS):
            raise ValueError("Gate feature/expert schema mismatch")
        weights=spec["coefficients"]
        if (len(weights)!=6 or any(len(row)!=9 for row in weights) or
                any(not math.isfinite(value) for row in weights for value in row)):
            raise ValueError("Gate model must contain six rows of nine finite coefficients")
        super().__init__(team,policy_name="direct")
        models=wp.array([weights],dtype=float,device=self.device)
        self.policy=GatePolicy(self.policy.policy_ids,wp.zeros((1,2),dtype=int,device=self.device),models)
        self.name="learned_gate"


@wp.kernel(enable_backward=False)
def _sample(mu:wp.array3d(dtype=float),eps:wp.array3d(dtype=float),pop:wp.array3d(dtype=float),
            seed:int,sigma:float):
    pair,e,k=wp.tid()
    rng=wp.rand_init(seed,(pair*6+e)*9+k)
    z=wp.randn(rng)
    eps[pair,e,k]=z
    pop[2*pair,e,k]=mu[0,e,k]+sigma*z
    pop[2*pair+1,e,k]=mu[0,e,k]-sigma*z


@wp.kernel(enable_backward=False)
def _update(mu:wp.array3d(dtype=float),eps:wp.array3d(dtype=float),rewards:wp.array(dtype=float),
            moment:wp.array2d(dtype=float),variance:wp.array2d(dtype=float),generation:int,
            sigma:float,rate:float):
    e,k=wp.tid()
    gradient=float(0.)
    for j in range(4):
        gradient+=(rewards[2*j]-rewards[2*j+1])*eps[j,e,k]
    gradient=gradient/(8.*sigma)
    m=.9*moment[e,k]+.1*gradient
    v=.999*variance[e,k]+.001*gradient*gradient
    moment[e,k]=m
    variance[e,k]=v
    corrected_m=m/(1.-wp.pow(.9,float(generation)))
    corrected_v=v/(1.-wp.pow(.999,float(generation)))
    mu[0,e,k]+=rate*corrected_m/(wp.sqrt(corrected_v)+1.e-8)


@wp.kernel(enable_backward=False)
def _jobs(first:int,nl:int,seed:int,opponents:wp.array(dtype=int),mode:wp.array(dtype=int),
          styles:wp.array2d(dtype=int),model_index:wp.array2d(dtype=int),
          seeds:wp.array(dtype=int),gold_seeds:wp.array(dtype=int)):
    w=wp.tid()
    job=first+w
    side=job%2
    board=(job//2)%nl
    opponent=(job//(2*nl))%opponents.shape[0]
    candidate=job//(2*nl*opponents.shape[0])
    seeds[w]=seed+board
    gold_seeds[w]=seed+800000+board
    styles[w,side]=wp.where(mode[candidate]<0,0,mode[candidate])
    styles[w,1-side]=opponents[opponent]
    model_index[w,side]=wp.where(mode[candidate]<0,candidate,-1)
    model_index[w,1-side]=-1


@wp.kernel(enable_backward=False)
def _usage(first:int,reg:wp.array3d(dtype=int),gold:wp.array3d(dtype=int),
           rows:wp.array2d(dtype=int),usage:wp.array3d(dtype=int)):
    w,k=wp.tid()
    side=(first+w)%2
    usage[w,0,k]=reg[w,side,k]
    usage[w,1,k]=wp.where(rows[w,4]!=0,gold[w,side,k],0)


@wp.kernel(enable_backward=False)
def _usage_sum(rows:wp.array2d(dtype=int),usage:wp.array3d(dtype=int),
               summary:wp.array3d(dtype=int),games:int):
    c,period,k=wp.tid()
    n=int(0)
    for j in range(games):
        i=c*games+j
        if rows[i,0]!=0:
            n+=usage[i,period,k]
    summary[c,period,k]=n


@wp.kernel(enable_backward=False)
def _freeze(snapshots:wp.array3d(dtype=float),scores:wp.array(dtype=float),
            finalists:wp.array3d(dtype=float),selected:wp.array(dtype=int)):
    e,k=wp.tid()
    best=int(1)
    for j in range(2,4):
        if scores[j]>scores[best]:
            best=j
    finalists[0,e,k]=snapshots[best,e,k]
    finalists[1,e,k]=snapshots[0,e,k]
    finalists[2,e,k]=0.
    if e==0 and k==0:
        selected[0]=wp.where(scores[best]>=0.,best,-1)


@wp.kernel(enable_backward=False)
def _mirrored_returns(rows:wp.array2d(dtype=int),games:int,reward:wp.array(dtype=float),
                      common:wp.array(dtype=int)):
    p=wp.tid()
    pos=(2*p)*games
    neg=pos+games
    valid=int(0)
    plus=float(0.)
    minus=float(0.)
    for i in range(0,games,2):
        if rows[pos+i,0]*rows[pos+i+1,0]*rows[neg+i,0]*rows[neg+i+1,0]!=0:
            for side in range(2):
                plus+=league._points(rows[pos+i+side,1],side)
                minus+=league._points(rows[neg+i+side,1],side)
            valid+=2
    reward[2*p]=plus/float(wp.max(1,valid))
    reward[2*p+1]=minus/float(wp.max(1,valid))
    common[p]=valid


def _write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")
    tmp.replace(path)


def _period(seeds,styles,indices,models,golden):
    arena=DeviceArena(seeds,golden=golden)
    control=GatePolicy(styles,indices,models)
    for _ in range(arena.max_control_steps):
        cars,pieces=arena.observe()
        control.control(cars,pieces,arena.ticks,arena.cmd,golden=golden,active=arena.active)
        arena.step()
    return arena.finish(),arena.ticks,control


def _batch(first,width,opponents,nl,seed,mode,models):
    styles=league.empty((width,2),int)
    indices=league.empty((width,2),int)
    seeds=league.empty(width,int)
    gold_seeds=league.empty(width,int)
    league.launch(_jobs,width,[first,nl,seed,opponents,mode,styles,indices,seeds,gold_seeds])
    r,rt,rp=_period(seeds,styles,indices,models,False)
    g,gt,gp=_period(gold_seeds,styles,indices,models,True)
    raw=league.empty((width,league.NCOLS),int)
    league.launch(league._record,width,[first,r["score"],r["winner"],r["valid"],r["health"],r["stats"],rt,
                  g["winner"],g["valid"],g["health"],g["stats"],gt,rp.switches,rp.commits,
                  rp.action_counts,rp.expert_switches,raw])
    usage=league.empty((width,2,43),int)
    league.launch(_usage,(width,43),[first,rp.route_stats,gp.route_stats,raw,usage])
    return raw,usage


def _stage(folder,models,modes,opponents,layouts,seed,batch):
    folder.mkdir(parents=True,exist_ok=True)
    nc=models.shape[0]
    games=2*len(opponents)*layouts
    all_rows=league.empty((nc*games,league.NCOLS),int)
    all_usage=league.empty((nc*games,2,43),int)
    mode=league.arr(modes)
    opps=league.arr([POLICY_ID[x] for x in opponents])
    start=monotonic()
    for first in range(0,nc*games,batch):
        width=min(batch,nc*games-first)
        path=folder/f"matches_{first:05}_{width}.npz"
        if path.is_file():
            with np.load(path,allow_pickle=False) as f:
                r,u=f["rows"],f["usage"]
                if r.shape!=(width,league.NCOLS) or u.shape!=(width,2,43):
                    raise ValueError(f"Checkpoint shape mismatch: {path}")
                if r.dtype!=np.int32 or u.dtype!=np.int32:
                    raise ValueError(f"Checkpoint dtype mismatch: {path}")
                rows,usage=league.arr(r),league.arr(u)
        else:
            rows,usage=_batch(first,width,opps,layouts,seed,mode,models)
            temp=path.with_suffix(".tmp")
            with temp.open("wb") as out:
                np.savez(out,rows=rows.numpy(),usage=usage.numpy())
            temp.replace(path)
        wp.copy(all_rows.flatten(),rows.flatten(),dest_offset=first*league.NCOLS,count=width*league.NCOLS)
        wp.copy(all_usage.flatten(),usage.flatten(),dest_offset=first*86,count=width*86)
        print(f"{folder.name}  {first+width}/{nc*games}  {monotonic()-start:.1f}s",flush=True)
    stats,score,rank,_=league.stats_for(all_rows,nc,len(opponents),layouts)
    totals=wp.zeros((nc,12),dtype=float,device=DEVICE)
    actions=wp.zeros((nc,30),dtype=int,device=DEVICE)
    league.launch(league._aggregate,nc,[all_rows,stats,totals,actions,layouts,len(opponents)])
    usage_summary=league.empty((nc,2,43),int)
    league.launch(_usage_sum,(nc,2,43),[all_rows,all_usage,usage_summary,games])
    report=dict(seed=seed,layouts=layouts,opponents=opponents,stats=stats.numpy().tolist(),
                stat_fields=league.STAT_COLS,totals=totals.numpy().tolist(),
                total_fields=(*league.STAT_COLS,"valid_points_rate","paired_valid_points_rate"),
                selection_objective=score.numpy().tolist(),rank=rank.numpy().tolist(),
                route_expert_stats=usage_summary.numpy().tolist(),
                route_expert_fields="For each candidate, regulation then applicable overtime. Columns 0..5 moving route counts in expert order, 6..41 directed 6x6 changes row-major, 42 all moving-route switches.",
                wall_seconds=round(monotonic()-start,3))
    _write(folder/"summary.json",report)
    return all_rows,score,report


def _manifest(batch):
    files=("device_arena.py","device_policy.py","device_mixtures.py","device_search.py",
           "learned_gate.py","live_device.py")
    return dict(version=1,seeds=list(SEEDS),gold_seed_offset=800000,periods_s=[120,60],
                train=list(TRAIN),selection=list(SELECT),blind=list(BLIND),experts=list(EXPERTS),
                features=list(FEATURES),initial=[list(row) for row in INITIAL],
                training={"generations":3,"directions":4,"sigma":SIGMA,"adam_rate":RATE,
                    "noise_seed_base":4500000,"new_layouts_per_gen":2,
                    "reward":"Mean common valid color-swapped win points in mirrored perturbations. W=1,L=0,mass pending=.5. Zero common games gives zero pair gradient."},
                selection_rule="Compare all four snapshots. Select the best updated snapshot 1..3 for the learned arm, first wins ties. Score is 0.75 equal-weight mean opponent points + 0.25 worst opponent points; invalid pairs earn zero per scheduled pair.",
                blind_arms=["best_updated_gate","initial_gate","fixed_poach"],
                games={"train":192,"selection":48,"blind":192},batch=batch,
                feature_sources="Own tracks, local navigation, observed opponent, local goal memory and match clock. Golden periods use direct for both gate arms.",
                sources=["https://arxiv.org/abs/1703.03864","https://github.com/openai/evolution-strategies-starter"],
                sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in files})


def _model(coefficients,stage,generation):
    return dict(version=1,stage=stage,selected_generation=generation,features=FEATURES,experts=EXPERTS,
                coefficients=coefficients,rule="argmax on eligible route commit; golden=direct")


def campaign(out,batch,stop_after_selection):
    out.mkdir(parents=True,exist_ok=True)
    manifest=_manifest(batch)
    path=out/"manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8"))!=manifest:
        raise ValueError("This campaign directory belongs to another protocol or code revision")
    _write(path,manifest)
    mu=league.arr([INITIAL],float)
    history=league.empty((4,6,9))
    wp.copy(history.flatten(),mu.flatten(),count=54)
    m=wp.zeros((6,9),dtype=float,device=DEVICE)
    v=wp.zeros_like(m)
    for generation in range(1,GENERATIONS+1):
        pop=league.empty((2*PAIRS,6,9))
        eps=league.empty((PAIRS,6,9))
        league.launch(_sample,(PAIRS,6,9),[mu,eps,pop,4500000+generation,SIGMA])
        folder=out/f"train_{generation}"
        rows,_,_=_stage(folder,pop,[-1]*8,TRAIN,2,SEEDS[0]+10*(generation-1),batch)
        rewards=league.empty(8)
        common=league.empty(4,int)
        league.launch(_mirrored_returns,4,[rows,8,rewards,common])
        league.launch(_update,(6,9),[mu,eps,rewards,m,v,generation,SIGMA,RATE])
        wp.copy(history.flatten(),mu.flatten(),dest_offset=generation*54,count=54)
        _write(folder/"update.json",dict(raw_perturbation_returns=rewards.numpy().tolist(),
               common_games_per_direction=common.numpy().tolist(),coefficients=mu.numpy().tolist()[0]))
    _,selection,_=_stage(out/"selection",history,[-1]*4,SELECT,2,SEEDS[1],batch)
    final=league.empty((3,6,9))
    selected=league.empty(1,int)
    league.launch(_freeze,(6,9),[history,selection,final,selected])
    chosen=selected.numpy().tolist()[0]
    if chosen<0:
        raise RuntimeError("Updated snapshots have no valid paired selection matches")
    serialized=final.numpy().tolist()
    _write(out/"frozen_gate.json",_model(serialized[0],"pre_blind_selection",chosen))
    _write(out/"initial_gate.json",_model(serialized[1],"pre_training",0))
    if stop_after_selection:
        return
    rows,_,report=_stage(out/"blind",final,[-1,-1,POLICY_ID["poach"]],BLIND,8,SEEDS[2],batch)
    comparisons={}
    for rival,name in ((1,"initial_gate"),(2,"fixed_poach")):
        comparisons[name]={}
        for group,a,b in (("all",0,4),("seen_training",0,2),("held_opponents",2,4)):
            comparisons[name][group]=league.interval(rows,8,4,a,b,0,rival)
    _write(out/"result.json",dict(blind_arms=manifest["blind_arms"],opponents=BLIND,
           selected_generation=chosen,requested_games=manifest["games"],totals=report["totals"],
           total_fields=report["total_fields"],per_opponent=report["stats"],
           stat_fields=report["stat_fields"],paired_points_differences=comparisons,
           regulation_and_gold_usage=report["route_expert_stats"],usage_fields=report["route_expert_fields"]))


@wp.kernel(enable_backward=False)
def _check_optimizer(pop:wp.array3d(dtype=float),eps:wp.array3d(dtype=float),
                     center:wp.array3d(dtype=float),before:wp.array3d(dtype=float),
                     error:wp.array(dtype=int)):
    e,k=wp.tid()
    for p in range(4):
        if wp.abs(pop[2*p,e,k]+pop[2*p+1,e,k]-2.*before[0,e,k])>1.e-5:
            wp.atomic_or(error,0,1)
    # Synthetic return difference exists only for direction zero.
    if (center[0,e,k]-before[0,e,k])*eps[0,e,k]<=0.:
        wp.atomic_or(error,0,2)


@wp.kernel(enable_backward=False)
def _check_private(experts:wp.array2d(dtype=int),stats:wp.array3d(dtype=int),
                   feats:wp.array3d(dtype=float),cmd:wp.array2d(dtype=float),
                   error:wp.array(dtype=int)):
    for k in range(9):
        if feats[0,0,k]!=feats[2,0,k]:
            wp.atomic_or(error,0,4)
    if (experts[1,0]!=1 or experts[2,0]!=experts[0,0] or stats[1,0,1]!=1 or
            cmd[0,0]!=cmd[2,0] or cmd[0,1]!=cmd[2,1]):
        wp.atomic_or(error,0,8)


@wp.kernel(enable_backward=False)
def _return_fixture(rows:wp.array2d(dtype=int)):
    j=wp.tid()
    candidate=j//8
    rows[j,0]=1
    rows[j,1]=wp.where(candidate%2==0,j%2,1-j%2)
    if candidate==0 and j%8==0:
        rows[j,1]=-1
    if candidate==1 and j%8==4:
        rows[j,0]=0


@wp.kernel(enable_backward=False)
def _check_returns(reward:wp.array(dtype=float),common:wp.array(dtype=int),chosen:wp.array(dtype=int),
                   error:wp.array(dtype=int)):
    # Direction 0 loses one whole color pair to invalid physics. Of the
    # remaining six outcomes the positive arm wins five, one needs mass.
    if common[0]!=6 or wp.abs(reward[0]-5.5/6.)>1.e-6 or reward[1]!=0. or chosen[0]!=2:
        wp.atomic_or(error,0,16)


def check():
    from win_lab.device_policy import _observed_fixture
    mu=league.arr([INITIAL],float)
    before=wp.clone(mu)
    pop=league.empty((8,6,9))
    eps=league.empty((4,6,9))
    m=wp.zeros((6,9),dtype=float,device=DEVICE)
    v=wp.zeros_like(m)
    err=wp.zeros(1,dtype=int,device=DEVICE)
    league.launch(_sample,(4,6,9),[mu,eps,pop,4500001,SIGMA])
    league.launch(_update,(6,9),[mu,eps,league.arr([1,0,.5,.5,.5,.5,.5,.5],float),m,v,1,SIGMA,RATE])
    league.launch(_check_optimizer,(6,9),[pop,eps,mu,before,err])
    bot=GatePolicy(league.full((3,2),0,int),league.full((3,2),0,int),before)
    cars,pieces,ticks,cmd=league.empty((3,2,4)),league.empty((3,2,32,5)),league.empty(3,int),league.empty((3,4))
    league.launch(_observed_fixture,(3,2,32),[cars,pieces,ticks,0])
    bot.control(cars,pieces,ticks,cmd)
    league.launch(_check_private,1,[bot.expert_ids,bot.route_stats,bot.gate_features,cmd,err])
    rows=league.empty((64,league.NCOLS),int)
    common=league.empty(4,int)
    rets=league.empty(8)
    chosen=league.empty(1,int)
    league.launch(_return_fixture,64,[rows])
    league.launch(_mirrored_returns,4,[rows,8,rets,common])
    league.launch(_freeze,(6,9),[pop,league.arr([1,.1,.5,.5],float),league.empty((3,6,9)),chosen])
    league.launch(_check_returns,1,[rets,common,chosen,err])
    status=err.numpy().tolist()[0]
    print(f"CUDA gate optimizer/commit/private-observation test bitmask {status}",flush=True)
    if status:
        raise RuntimeError("Gate CUDA test failed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--check",action="store_true",help="Small CUDA kernel checks, no league physics.")
    p.add_argument("--stop-after-selection",action="store_true",help="Persist frozen model before opening the blind set.")
    a=p.parse_args()
    if a.batch<1:
        p.error("Positive batch size required")
    with wp.ScopedDevice(DEVICE):
        if a.check:
            check()
        else:
            campaign(a.out,a.batch,a.stop_after_selection)


if __name__=="__main__":
    main()
