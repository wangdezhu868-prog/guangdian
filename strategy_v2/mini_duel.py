"""Matched CUDA replays. Preserves all arms and every invalid result."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
import warp as wp
from strategy_v2.mini_motion import apply_motion, translated

ARMS = ("legacy", "serial", "project", "repeat")
ROLES = ("ppo", "br2", "br3", "raid")
HERE = Path(__file__).resolve().parent


def parity(device):
    from hardware_v3.electronics.chassis_link import body_velocity, tx
    import struct
    rng = np.random.default_rng(7481)
    v = rng.uniform(-.75, .75, (8192, 2)).astype("f")
    v = v[np.linalg.norm(v, axis=1) <= .75]
    v = np.vstack((v, np.array([[0,0],[.65,0],[0,-.65],[.6,.25]],dtype="f")))
    for limit in (.30, .65):
        ref = []
        for x,y in v.tolist():
            uart = tx(*body_velocity(x,y,0,0,limit))
            a,b,w = struct.unpack(">hhh", uart[3:9])
            ref.append((a,-b))
        got, invalid = translated(torch.tensor(v, device=device), limit)
        np.testing.assert_array_equal((got.cpu().numpy()*1000).round(), ref)
        assert not invalid.any()
    return len(v)*2


def play(runner, layouts, domain, golden, offset, limit):
    from strategy_v2.strategy_trials import RIVALS, GOLD, DomainRandomizationConfig
    layout = [(offset + i, r, side) for i in range(layouts) for r in ROLES for side in (0,1)]
    rows = layout * len(ARMS)
    n = len(layout)
    def order(a,b,s):
        return (a,b) if not s else (b,a)
    pairs = [order(GOLD["ppo" if golden else "br2"], RIVALS[r], s) for _,r,s in rows]
    sensors = [order(not golden, True, s) for _,_,s in rows]
    modes = [order((0,1,2,1)[j//n], 0, s) for j,(_,_,s) in enumerate(rows)]
    a = runner.arena
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(a.dev))):
        with apply_motion(a, modes, limit):
            out = runner._run_period([t[0] for t in rows], pairs, golden=golden,
                lidar_opponent=sensors,dr_seed=19031,
                dr_config=None if domain=="fixed" else DomainRandomizationConfig())
        for data in (a.q0, a._colors, a._values, a.dr_params, a.dr_delay):
            x = data.numpy().reshape(len(ARMS),n,-1)
            if not np.all(x == x[0:1]):
                raise RuntimeError("unpaired arena inputs")
        same = np.ones(n, dtype=bool)
        for x in (out["winner"],out["score"],out["foul_counts"],out["skill_usage"],
                  out["gold_time"],out["health"],a.settled_q.numpy()):
            b = x.reshape(len(ARMS),n,-1)
            same &= (b[1]==b[3]).all(1)
    result = []
    for j,(seed,role,side) in enumerate(rows):
        result.append(dict(domain=domain, phase="gold" if golden else "regular", seed=seed,
            role=role, side=side, arm=ARMS[j//n], health=int(out["health"][j]),
            valid=int(out["valid"][j]), winner=int(out["winner"][j]), own=int(out["score"][j,side]),
            rival=int(out["score"][j,1-side]), seconds=round(float(out["gold_time"][j]),4),
            alerts=int(out["foul_counts"][j,side].sum()), same=int(same[j%n])))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--layouts",type=int,default=24,choices=range(1,33))
    p.add_argument("--phase",choices=("gold","regular"),default="gold")
    p.add_argument("--limit",type=float,default=.65)
    p.add_argument("--seed",type=int,default=64100000)
    args=p.parse_args()
    if not .002 < args.limit <= .65 or not 0 < args.seed < 2**30:
        p.error("invalid wheel limit or seed")
    torch.set_num_threads(1)
    from strategy_v2.stable294_guarded import install,guard_layout
    engine=install()
    from strategy_v2.strategy_trials import MatchRunner,MODELS
    assert torch.cuda.is_available()
    n = args.layouts*len(ROLES)*2*len(ARMS)
    runner = MatchRunner(n, shared_localization=True)
    guard_layout(runner.arena)
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    paths = [HERE/f for f in ("mini_duel.py","mini_motion.py","match_runner.py","skills.py",
                              "arena_v2.py","mini_kernels.py","stable294_guarded.py")]
    paths += [HERE.parent/"hardware_v3/electronics/chassis_link.py",*(MODELS[k] for k in ROLES[:3])]
    info = dict(gpu=torch.cuda.get_device_name(), parity=parity("cuda:0"), engine=engine,
                sources={str(f.relative_to(HERE.parent).as_posix()):digest(f) for f in paths},
                phase=args.phase, seed=args.seed, layouts=args.layouts, wheel_limit=args.limit,
                candidate="ppo" if args.phase=="gold" else "br2", roles=ROLES, arms=ARMS,
                scope="only candidate execution changes, zero yaw error, simulator opponents")
    args.dest.mkdir(exist_ok=False,parents=True)
    (args.dest/"protocol.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    for i,name in enumerate(("fixed","noise")):
        start=time.monotonic()
        result=play(runner,args.layouts,name,args.phase=="gold",args.seed+10000*i,args.limit)
        with (args.dest/(name+".csv")).open("x",encoding="utf8",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
        print(name,n,"valid",sum(t["valid"] for t in result),"repeated",sum(t["same"] for t in result)//4,
              "elapsed",round(time.monotonic()-start,1),"GPU free",torch.cuda.mem_get_info()[0],flush=True)


if __name__=="__main__":
    main()
