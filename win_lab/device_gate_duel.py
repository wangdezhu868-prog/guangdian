"""Frozen CEM versus frozen ES gate on 24 new layouts, with both color assignments."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import warp as wp

from win_lab import device_search as league
from win_lab.device_arena import DeviceArena
from win_lab.device_policy import DevicePolicy, POLICY_ID
from win_lab.learned_gate import EXPERTS, FEATURES, GatePolicy, OUT as GATE_DIR
from win_lab.live_device import DEFAULT_MODEL, read_model

FIRST_SEED = 6403000
LAYOUTS = 24
BOOTSTRAP_SEED = 6413801
DEVICE = "cuda:0"
FIELDS = ("layout_seed","overtime_seed","cem_side","reg_red","reg_white","reg_valid",
          "reg_health","reg_winner","went_to_overtime","gold_mask","gold_end_ms",
          "gold_valid","gold_health","final_winner","valid","cem_result","cem_reference_error")


@wp.kernel(enable_backward=False)
def _seating(first:int,style:int,source:wp.array(dtype=float),seeds:wp.array(dtype=int),
             gold_seeds:wp.array(dtype=int),styles:wp.array2d(dtype=int),
             gates:wp.array2d(dtype=int),weights:wp.array3d(dtype=float)):
    w,t,k=wp.tid()
    j=first+w
    cem=t==j%2
    if k==0:
        styles[w,t]=wp.where(cem,style,0)
        gates[w,t]=wp.where(cem,-1,0)
        if t==0:
            seeds[w]=FIRST_SEED+j//2
            gold_seeds[w]=FIRST_SEED+j//2+800000
    weights[w,t,k]=wp.where(cem,source[k],0.5)


@wp.kernel(enable_backward=False)
def _parity(first:int,cmd:wp.array2d(dtype=float),ref_cmd:wp.array2d(dtype=float),
            action:wp.array2d(dtype=int),ref_action:wp.array2d(dtype=int),
            expert:wp.array2d(dtype=int),ref_expert:wp.array2d(dtype=int),
            route:wp.array4d(dtype=float),ref_route:wp.array4d(dtype=float),errors:wp.array(dtype=int)):
    w=wp.tid()
    side=(first+w)%2
    if action[w,side]!=ref_action[w,side] or expert[w,side]!=ref_expert[w,side]:
        wp.atomic_or(errors,w,1)
    for axis in range(2):
        k=2*side+axis
        if wp.abs(cmd[w,k]-ref_cmd[w,k])>1.e-6:
            wp.atomic_or(errors,w,2)
        for p in range(4):
            if wp.abs(route[w,side,p,axis]-ref_route[w,side,p,axis])>.001:
                wp.atomic_or(errors,w,4)


def period(first,seeds,styles,gates,weights,coefficients,golden,errors):
    arena=DeviceArena(seeds,golden=golden)
    policy=GatePolicy(styles,gates,coefficients)
    policy.weights=weights
    # Replay the very same local observations through an independent original
    # DevicePolicy for both CEM color assignments in the first two rows of each
    # batch, every control tick. Its commands never reach the physical world.
    n=min(2,arena.n)
    reference=DevicePolicy(n,styles[:n],weights[:n],device=DEVICE)
    command=wp.empty((n,4),dtype=float,device=DEVICE)
    ref_cars,ref_pieces=arena.cars[:n],arena.pieces[:n]
    ref_ticks,ref_active=arena.ticks[:n],arena.active[:n]
    for _ in range(arena.max_control_steps):
        cars,pieces=arena.observe()
        policy.control(cars,pieces,arena.ticks,arena.cmd,golden=golden,active=arena.active)
        reference.control(ref_cars,ref_pieces,ref_ticks,command,golden=golden,active=ref_active)
        league.launch(_parity,n,[first,arena.cmd,command,policy.actions,reference.actions,
                      policy.expert_ids,reference.expert_ids,policy.route,reference.route,errors])
        arena.step()
    return arena.finish()


@wp.kernel(enable_backward=False)
def _record(first:int,rscore:wp.array2d(dtype=int),rw:wp.array(dtype=int),rv:wp.array(dtype=int),
            rh:wp.array(dtype=int),gw:wp.array(dtype=int),gv:wp.array(dtype=int),gh:wp.array(dtype=int),
            mask:wp.array(dtype=int),event:wp.array(dtype=float),err:wp.array(dtype=int),
            rows:wp.array2d(dtype=int)):
    w=wp.tid()
    j=first+w
    cem=j%2
    ot=rv[w]!=0 and rw[w]==-1
    valid=rv[w]!=0 and (not ot or gv[w]!=0) and err[w]==0
    winner=wp.where(ot,gw[w],rw[w])
    rows[j,0]=FIRST_SEED+j//2
    rows[j,1]=wp.where(ot,FIRST_SEED+j//2+800000,-1)
    rows[j,2]=cem
    rows[j,3]=rscore[w,0]
    rows[j,4]=rscore[w,1]
    rows[j,5]=rv[w]
    rows[j,6]=rh[w]
    rows[j,7]=rw[w]
    rows[j,8]=int(ot)
    rows[j,9]=wp.where(ot,mask[w],-1)
    rows[j,10]=wp.where(ot,wp.where(mask[w]!=0,int(wp.round(event[w]*1000.)),60000),-1)
    rows[j,11]=wp.where(ot,gv[w],-1)
    rows[j,12]=wp.where(ot,gh[w],-1)
    rows[j,13]=wp.where(valid,winner,-2)
    rows[j,14]=int(valid)
    rows[j,15]=wp.where(valid,wp.where(winner==-1,0,wp.where(winner==cem,1,-1)),-2)
    rows[j,16]=err[w]


@wp.kernel(enable_backward=False)
def _layout_scores(rows:wp.array2d(dtype=int),arm:int,total:wp.array(dtype=float),
                   paired:wp.array(dtype=int),summary:wp.array2d(dtype=int)):
    layout=wp.tid()
    complete=rows[2*layout,14]*rows[2*layout+1,14]
    points=float(0.)
    for side in range(2):
        j=2*layout+side
        good=rows[j,14]
        outcome=rows[j,15]
        if arm==1:
            outcome=-outcome
        wp.atomic_add(summary,arm,0,good*int(outcome==1))
        wp.atomic_add(summary,arm,1,good*int(outcome==-1))
        wp.atomic_add(summary,arm,2,good*int(outcome==0))
        wp.atomic_add(summary,arm,3,good)
        wp.atomic_add(summary,arm,4,1-good)
        wp.atomic_add(summary,arm,5,good*rows[j,8])
        wp.atomic_or(summary,arm,6,rows[j,16])
        points+=wp.where(outcome==0,.5,float(outcome==1))
    total[layout]=float(complete)*points
    paired[layout]=complete*2


def intervals(rows):
    summary=wp.zeros((2,7),dtype=int,device=DEVICE)
    reports={}
    for arm,label in enumerate(("CEM","ES")):
        pts,counts=league.empty(LAYOUTS),league.empty(LAYOUTS,int)
        league.launch(_layout_scores,LAYOUTS,[rows,arm,pts,counts,summary])
        estimates=league.empty(league.BOOT*2)
        indices=league.empty(league.BOOT*2,int)
        stats=league.empty(5)
        league.launch(league._bootstrap,league.BOOT,[pts,counts,BOOTSTRAP_SEED,estimates,indices])
        wp.utils.radix_sort_pairs(estimates,indices,league.BOOT)
        league.launch(league._interval,1,[pts,counts,estimates,league.BOOT,stats])
        n,point,lo,hi,nonempty=stats.numpy().tolist()
        reports[label]=dict(paired_valid_games=int(n),paired_points=point if n else None,
                            layout_percentile_95=[lo,hi] if nonempty else None)
    return summary.numpy().tolist(),reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cem",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--gate",type=Path,default=GATE_DIR/"frozen_gate.json")
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("results")/"gate_duel.json")
    p.add_argument("--batch",type=int,default=48)
    args=p.parse_args()
    if args.batch<2 or args.batch%2:
        p.error("Use an even batch of at least two to keep each color pair together")
    style,weights=read_model(args.cem)
    cem=json.loads(args.cem.read_text(encoding="utf8"))
    gate=json.loads(args.gate.read_text(encoding="utf8"))
    if not cem.get("selected_before_blind") or gate.get("stage")!="pre_blind_selection":
        raise ValueError("Both inputs must be pre-blind frozen models")
    if gate["features"]!=list(FEATURES) or gate["experts"]!=list(EXPERTS):
        raise ValueError("Gate feature or expert schema mismatch")
    coeffs=gate["coefficients"]
    if (len(coeffs)!=6 or any(len(row)!=9 for row in coeffs) or
            any(not math.isfinite(v) for row in coeffs for v in row)):
        raise ValueError("Gate coefficient matrix must be finite and 6 by 9")
    source=league.digests()
    if source!=cem["source_sha256"]:
        raise ValueError("CEM frozen source hashes differ from the installed league")
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    with wp.ScopedDevice(DEVICE):
        wgpu=league.arr(weights,float)
        models=league.arr([coeffs],float)
        rows=league.empty((2*LAYOUTS,len(FIELDS)),int)
        for first in range(0,2*LAYOUTS,args.batch):
            n=min(args.batch,2*LAYOUTS-first)
            seeds,gold_seeds=league.empty(n,int),league.empty(n,int)
            styles,gates=league.empty((n,2),int),league.empty((n,2),int)
            both_weights=league.empty((n,2,12))
            err=wp.zeros(n,dtype=int,device=DEVICE)
            league.launch(_seating,(n,2,12),[first,POLICY_ID[style],wgpu,seeds,gold_seeds,styles,gates,both_weights])
            reg=period(first,seeds,styles,gates,both_weights,models,False,err)
            gold=period(first,gold_seeds,styles,gates,both_weights,models,True,err)
            league.launch(_record,n,[first,reg["score"],reg["winner"],reg["valid"],reg["health"],
                          gold["winner"],gold["valid"],gold["health"],gold["gold_mask"],gold["gold_time"],err,rows])
        summary,ci=intervals(rows)
        data=rows.numpy().tolist()
    fields=("wins","losses","pending_mass","valid","invalid","overtimes","reference_error")
    result=dict(cem_model=str(args.cem),gate_model=str(args.gate),model_sha256=[digest(args.cem),digest(args.gate)],
                source_sha256={**source,**{n:digest(Path(__file__).with_name(n)) for n in
                    ("learned_gate.py","device_gate_duel.py","live_device.py")}},
                first_seed=FIRST_SEED,layouts=LAYOUTS,golden_seed_offset=800000,batch=args.batch,
                cem_style=style,cem_weights=weights,es_selected_generation=gate["selected_generation"],
                totals={arm:dict(zip(fields,row)) for arm,row in zip(("CEM","ES"),summary)},intervals=ci,
                interval_method="2048 resamples of complete color-swapped layout clusters, empirical percentile CI for points per game, W=1/pending=.5/L=0. Totals count individual valid games. Conditional on these two frozen controllers and simulator.",
                bootstrap_seed=BOOTSTRAP_SEED,codebook="Side 0 red, 1 white; winner -1 needs weighing, -2 invalid. CEM result +1 win/0 weighing/-1 loss/-2 invalid. Unplayed overtime fields -1.",
                parity="Each control tick, two rows per batch (one of each color) compared against original DevicePolicy. Bits 1 action/expert, 2 command, 4 route.",
                row_fields=FIELDS,matches=data)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    league.atomic_json(args.out,result)
    if summary[0][6]:
        raise RuntimeError("CEM controller parity failed; inspect reference_error before interpreting results")
    print(json.dumps(dict(totals=result["totals"],intervals=ci)),flush=True)


if __name__=="__main__":
    main()
