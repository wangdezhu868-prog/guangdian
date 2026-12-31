"""Record both GPU policies and their local observations at 0.30-second intervals."""
import argparse
import json
from pathlib import Path

import warp as wp

from replay import write_replay
from win_lab.device_arena import DeviceArena, _scoring
from win_lab.device_policy import ACTIONS, FEATURES, POLICY_ID, POLICY_NAMES, DevicePolicy
from win_lab.live_device import DEFAULT_MODEL, read_model


@wp.kernel(enable_backward=False)
def _record(t: int, q: wp.array2d(dtype=float), colors: wp.array2d(dtype=int),
            values: wp.array2d(dtype=int), cars: wp.array3d(dtype=float),
            obs: wp.array4d(dtype=float), action: wp.array2d(dtype=int),
            phase: wp.array2d(dtype=int), route: wp.array4d(dtype=float),
            delta: wp.array3d(dtype=float), changes: wp.array2d(dtype=int),
            expert: wp.array2d(dtype=int), expert_changes: wp.array2d(dtype=int),
            positions: wp.array3d(dtype=float), local: wp.array4d(dtype=float),
            plans: wp.array3d(dtype=float), scores: wp.array2d(dtype=int)):
    i = wp.tid()
    k = 4 + 3*i
    color = colors[0,i]
    positions[t,i,0] = q[0,k]*1000.0
    positions[t,i,1] = q[0,k+1]*1000.0
    eligible = _scoring(q[0,k],q[0,k+1],color)
    positions[t,i,2] = float(eligible)
    if eligible:
        wp.atomic_add(scores,t,color-1,values[0,i])
    for s in range(2):
        for j in range(5):
            local[t,s,i,j] = obs[0,s,i,j]
    if i<2:
        plans[t,i,0] = float(action[0,i])
        plans[t,i,1] = float(phase[0,i])
        plans[t,i,2] = q[0,2*i]*1000.0
        plans[t,i,3] = q[0,2*i+1]*1000.0
        for j in range(4):
            plans[t,i,4+j] = cars[0,i,j]
            for axis in range(2):
                plans[t,i,8+2*j+axis] = route[0,i,j,axis]
        plans[t,i,16] = delta[0,i,0]
        plans[t,i,17] = delta[0,i,1]
        plans[t,i,18] = float(changes[0,i])
        plans[t,i,19] = float(expert[0,i])
        plans[t,i,20] = float(expert_changes[0,i])


def record(seed, model, opponent, output):
    name, weights = read_model(model)
    if opponent not in POLICY_ID:
        raise ValueError(f"Unknown opponent {opponent}")
    dev = wp.get_device("cuda:0")
    with wp.ScopedDevice(dev):
        a = DeviceArena([seed])
        ids = wp.array([[POLICY_ID[name], POLICY_ID[opponent]]], dtype=int)
        traits = wp.array([[weights,[.5]*len(FEATURES)]],dtype=float)
        p = DevicePolicy(1,policy_ids=ids,weights=traits,device=dev)
        stride = 2
        n = a.max_control_steps//stride+1
        positions = wp.empty((n,32,3),dtype=float)
        observed = wp.empty((n,2,32,5),dtype=float)
        plans = wp.empty((n,2,21),dtype=float)
        scores = wp.zeros((n,2),dtype=int)
        def capture(i,q):
            wp.launch(_record,32,[i,q,a._colors,a._values,a.cars,a.pieces,p.actions,p.phase,
                                  p.route,p.expected_delta,p.switches,p.expert_ids,p.expert_switches,
                                  positions,observed,plans,scores],device=dev)
        for i in range(a.max_control_steps):
            cars, disks = a.observe()
            p.control(cars,disks,a.ticks,a.cmd,golden=False,active=a.active)
            if i%stride == 0:
                capture(i//stride,a.data.qpos)
            a.step()
        # Last onboard sample remains the last image supplied to the car.
        result = a.finish()
        capture(n-1,result["settled_q"])
        if not result["valid"].numpy()[0]:
            raise RuntimeError("Replay did not finish a valid regulation round")
        positions, observed, plans, scores = (arr.numpy() for arr in (positions,observed,plans,scores))
        colors, values = result["disc_colors"].numpy()[0],result["disc_values"].numpy()[0]
        final_scores = result["score"].numpy()[0].tolist()
        if scores[-1].tolist() != final_scores:
            raise RuntimeError("Replay score differs at the saved first settled state")
    # Format the completed device trace for the offline viewer.
    teams = ("red","white")
    frames = []
    for i in range(n):
        truth = positions[i]
        f = dict(t=round(i*stride*.15,2),s=scores[i].tolist(),c=[],p=truth[:,:2].round(2).tolist(),
                 g=[j for j in range(32) if truth[j,2]],a=[],v=[])
        for s,team in enumerate(teams):
            row = plans[i,s]
            action,phase = int(row[0]),int(row[1])
            f["c"].append(row[2:4].round(1).tolist())
            route = row[8:16].reshape(4,2).round(1).tolist()
            f["a"].append(dict(action=ACTIONS[action] if action>=0 else "idle",
                               route=route[phase:] if 0<=phase<4 else [],
                               push_start=route[2] if 0<=phase<4 else None,
                               push_end=route[3] if 0<=phase<4 else None,
                               switches=int(row[18]), expert=POLICY_NAMES[int(row[19])] if row[19]>=0 else None,
                               expert_switches=int(row[20]), expected_own_delta=round(float(row[16]),2),
                               expected_opp_delta=round(float(row[17]),2)))
            c = {team: row[4:6].round(1).tolist()}
            if row[6]>=0:
                c[teams[1-s]] = row[6:8].round(1).tolist()
            pieces = [[j,round(float(x),1),round(float(y),1),teams[int(col)] if col>=0 else "unknown",
                       str(int(val)) if val>0 else "unknown",round(float(age),2)]
                      for j,(x,y,col,val,age) in enumerate(observed[i,s]) if age>=0]
            f["v"].append(dict(c=c,p=pieces))
        frames.append(f)
    replay = dict(seed=seed, policies=[name,opponent],view="local",engine="cuda",mirror=bool(seed%2),
                  car=[300,300],score=final_scores,time=120,frames=frames,
                  meta=[[j,teams[int(colors[j])-1],str(int(values[j]))] for j in range(32)])
    write_replay(replay,output)
    return final_scores


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=780031)
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    parser.add_argument("--opponent",default="poach")
    parser.add_argument("--out",type=Path,default=DEFAULT_MODEL.with_name("对抗回放.html"))
    opts=parser.parse_args()
    print(record(opts.seed,opts.model,opts.opponent,opts.out))
