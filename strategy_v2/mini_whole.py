"""Play whole294 with the same wheel arms as mini_duel and new regular layouts."""
from argparse import ArgumentParser, Namespace
import csv
import gc
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
import warp as wp

from strategy_v2.mini_duel import ARMS, ROLES, HERE, parity
from strategy_v2.mini_motion import apply_motion


def runner_type():
    from strategy_v2.shift294_trial import inspector
    from strategy_v2.mind_arena import MindGames
    from strategy_v2.watch_rule import row

    class Regulation(inspector()):
        def prepare_trial(self, n):
            # All rivals here are external. No early-arm interventions.
            self.fork = None
            self.policy = np.zeros(self.n, dtype=int)
            self.sequence = [np.zeros_like(self.policy) for _ in range(3)]
            self.ready = []
            self.tape = torch.zeros((self.n,11,58),device=self.device)

        def control(self,t,car,k,sums):
            if t < 680:
                if t % 4 == 0:
                    self.series[:,t//4] = row(torch,self.hist,self.ctx[self.player])
                return MindGames.control(self,t,car,k,sums)
            return super().control(t,car,k,sums)
    return Regulation


@torch.no_grad()
def run(domain, seed, layouts, limit):
    from strategy_v2.stable294_guarded import guard_layout
    layout = [(seed+i,r,s) for r in ROLES for i in range(layouts) for s in (0,1)]
    n = len(layout)
    g = runner_type()(n*len(ARMS),shared_localization=True)
    a = g.arena
    guard_layout(a)
    args = Namespace(seed=seed,layouts=layouts,name=domain,dr=domain=="noise")
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,[("read",r) for r in ROLES]*len(ARMS),external=True)
        g.start(layouts)
        modes = [(m,0) if not s else (0,m) for m in (0,1,2,1) for _,_,s in layout]
        assert np.array_equal(a.seeds.numpy(),[p[0] for p in layout]*4)
        for data in (a.q0,a._colors,a._values,a.dr_params,a.dr_delay):
            v=data.numpy().reshape(4,n,-1)
            if not np.all(v==v[0:1]):
                raise RuntimeError("unpaired world inputs")
        same=torch.ones(n,dtype=torch.bool,device=g.device)
        def compare(x):
            z=x.reshape(4,n,-1)
            same.logical_and_((z[1] == z[3]).all(1))
        with apply_motion(a,modes,limit):
            for t in range(800):
                g.tick(t)
                compare(wp.to_torch(a.data.qpos))
                compare(wp.to_torch(a.data.qvel))
                compare(wp.to_torch(a.cmd))
        g.result()
        assert len(g.sequence)==6
        for v in (a.settled_q,a.foul_counts,a.score,a.health,a.winner):
            compare(wp.to_torch(v))
        repeat=same.cpu().numpy()
        win,score,health,valid,alerts=[x.numpy().copy() for x in
            (a.winner,a.score,a.health,a.valid,a.foul_counts)]
    rows=[]
    for j,(board,role,side) in enumerate(layout*4):
        rows.append(dict(domain=domain,phase="whole",seed=board,role=role,side=side,
            arm=ARMS[j//n],health=int(health[j]),valid=int(valid[j]),winner=int(win[j]),
            own=int(score[j,side]),rival=int(score[j,1-side]),seconds=120,
            alerts=int(alerts[j,side].sum()),same=int(repeat[j%n]),
            **{f"decision_{t}":int(v[j]) for t,v in zip((102,105,111),g.sequence[3:])}))
    return rows


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--layouts",type=int,choices=range(1,33),default=24)
    parser.add_argument("--seed",type=int,default=63300000)
    parser.add_argument("--limit",type=float,default=.65)
    args=parser.parse_args()
    if not .002 < args.limit <= .65 or not 0 < args.seed < 2**30:
        parser.error("invalid wheel limit or seed")
    from strategy_v2.stable294_guarded import install
    engine=install()
    from strategy_v2.shift294_trial import protocol
    torch.set_num_threads(1)
    files=[HERE/name for name in ("mini_whole.py","mini_duel.py","mini_motion.py",
                                 "../hardware_v3/electronics/chassis_link.py")]
    info=dict(gpu=torch.cuda.get_device_name(),parity=parity("cuda"),engine=engine,
              sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
              seed=args.seed,layouts=args.layouts,wheel_limit=args.limit,
              regular_input_hashes=protocol()["files"],candidate="whole294",roles=ROLES,arms=ARMS,
              scope="only candidate execution changes; opponent tracks simulated by lidar")
    args.dest.mkdir(exist_ok=False,parents=True)
    (args.dest/"protocol.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    for j,name in enumerate(("fixed","noise")):
        start=time.monotonic()
        rows=run(name,args.seed+10000*j,args.layouts,args.limit)
        with (args.dest/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name,len(rows),"valid",sum(r["valid"] for r in rows),
              "matched",sum(r["same"] for r in rows)//4,"seconds",time.monotonic()-start,flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
