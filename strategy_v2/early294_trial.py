"""Matched early forks. Run once in a fresh GPU worker with -m strategy_v2.early294_trial run.

No controller sees referee state. All branches use the existing read prefix.
The last repeated continuation is reused as the unchanged prefix for later forks.
"""
from argparse import Namespace
from pathlib import Path
import sys
import time

import numpy as np

from strategy_v2.pulse_data import ROOT, digest, read, save

OUT = ROOT / "results/early294"
SEED, BOARDS, TRAIN = 46100000, 64, 40
TICKS, H, CHECKS = (240, 400, 600), 64, (8, 20, 40, 64)
ROLES = ("buzzer", "br3", "ppo", "raid", "br2", "shadow", "mirror", "defender",
         "read", "press", "chase", "returner")
ARMS = ("read", "raid", "draw", "recall", "recall_cross", "repeat")
FIELDS = ("rival_x", "rival_y", "score", "against", "ram", "pin", "restart", "x", "y",
          "rival_cmd_x", "rival_cmd_y", "cmd_x", "cmd_y", "stage", "intent", "draw_hits",
          "recall_hits", "switches", "flank", "avoidance")
# Coordinates are metres with home at left, y centered. Both commands in m/s
# in the same convention, before actuator delay and limiting. t0 is before control.
N = len(ARMS) - 1


def design():
    files = ("early294_trial", "early294_fit", "mind_arena", "mind_features", "lanes_motion",
             "watch_rule", "feint_arena", "feint_plan", "feint_motion", "stable294_guarded",
             "stable294_engine", "stable294_rows", "arena_v2", "mini_geometry", "exit_rollout",
             "strategy_trials", "pulse_data", "flow_features", "flow_net", "closing", "both294")
    return dict(seed=SEED, boards=BOARDS, train_first=TRAIN, roles=list(ROLES), dr=False,
                arms=list(ARMS), fields=list(FIELDS), ticks=list(TICKS), checks=list(CHECKS),
                dt=.15, end=H, sha={f:digest(ROOT/(f+".py")) for f in files},
                net=digest(ROOT/"results/flow/model.pt"),
                primary="Fixed play only. Held external 8 opponents. Compare local ExtraTrees "
                "selector vs read at 9.6s net-score change. 8192 whole-board bootstrap replicates. "
                "Safety label = new ram/pin/restart. No inference of final wins.",
                secondary="Internal 4 roles, individual times, conditional gate exposure, "
                "paired direction effects, and matched recall vs recall_cross are descriptive.",
                intervention="Fresh only. Retain read otherwise. All forced options apply the same "
                "lanes_motion velocity guard. recall_cross changes only at the first detected "
                "return during the forced probe. No reset for unchanged arms. Replay mandatory.",
                inputs="11 local observations spaced 0.60s, visible own controller state, clock. "
                "No identity, global physical states, actual score or future in prediction. "
                "Split by layout across all roles, sides, times and actions.")


def allocation(t, n):
    order = np.random.default_rng(SEED+t).random((n, N)).argsort(axis=1)
    return np.column_stack((order, np.full(n, N)))


def canonical(values, order):
    return values[np.arange(len(order))[:,None], np.argsort(order, axis=1)]


def redirect(xp, state, i, changed, mode, wing):
    """Replace step()'s cash continuation exactly on observed recall, not on timeout."""
    state[i, 0] = xp.where(changed, 4., state[i, 0])
    state[i, 11] += changed
    state[i, 12] -= changed * 1.
    mode[i] = xp.where(changed, 8, mode[i])
    wing[i] = xp.where(changed, -wing[i], wing[i])


def collector():
    import torch
    import warp as wp

    from strategy_v2.arena_v2 import NCON, NJ
    from strategy_v2.feint_plan import step
    from strategy_v2.fork20 import fingerprint
    from strategy_v2.lanes_motion import fresh, steer
    from strategy_v2.mind_arena import MindGames
    from strategy_v2.mind_features import prime
    from strategy_v2.watch_rule import row

    class Early(MindGames):
        def prepare_trial(self, n):
            rival = (2*self.idx+1-self.side)[8*2*n:]
            self.code[rival] = torch.tensor([4,5,6,7], device=self.device,
                dtype=self.code.dtype).repeat_interleave(2*n)
            self.assign()
            self.tape = torch.zeros((self.n,11,58),device=self.device)
            self.records += ("tape",)
            self.fork = None

        def control(self, t, car, k, sums):
            i = self.player
            if t % 4 == 0:
                self.tape.copy_(self.tape.roll(-1, 1))
                self.tape[:,-1] = row(torch, self.hist, self.ctx[i])
            if self.fork is None:
                return super().control(t,car,k,sums)
            if t == self.fork:
                ready = fresh(k[i])
                self.signature = fingerprint([self.tape,car,k,sums,self.state,self.h,self.now,
                    self.future,self.prev_cmd,wp.to_torch(self.arena.data.qpos),
                    wp.to_torch(self.arena.data.qvel)] + [h for _,_,h in self.nets])
                self.entry = dict(x=self.tape.clone(), plan=self.state[i].clone(), fresh=ready)
                active = ready & (self.arm > 0) & (self.arm < N)
                self.pending = active & (self.arm == 4)
                self.release = active
                # Negative codes are exact passthrough. Zero in prime() would
                # erase a pre-existing plan and break the read comparator.
                self.pick[i] = torch.where(active,self.arm.clamp(max=3),-1).int()
                prime(torch,self.pick,t*.15,car,k,self.teams,self.state)
            prior = self.state[i,9]
            mode,wing = step(torch,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,
                             self.teams,self.state)
            changed = self.pending & (self.state[i,9] > prior)
            redirect(torch,self.state,i,changed,mode,wing)
            self.pending &= self.state[i,0] == 3.
            return mode,wing

        def handle(self,cars,kin,ticks,active,mask,chosen,switch,cmd):
            ans = super().handle(cars,kin,ticks,active,mask,chosen,switch,cmd)
            if self.fork is not None:
                i = self.player
                xy = wp.to_torch(ans).view(-1,2)
                me = wp.to_torch(cars).flatten(0,1)[i,:2]
                other = wp.to_torch(kin).flatten(0,1)[i,:5]
                alt,code = steer(torch,me,other,xy[i])
                xy[i] = torch.where(self.release[:,None],alt,xy[i])
                self.prev_cmd[i] = xy[i]
                self.avoid = torch.where(self.release,code,0)
            return ans

        def pose(self):
            q = wp.to_torch(self.arena.data.qpos)[:,:4].reshape(self.n,2,2)[self.slots]
            me = torch.stack((torch.where(self.side==0,q[:,0],3.-q[:,0]),q[:,1]-1.),1)
            return torch.cat((self.telemetry(),me),1)

        def segment(self,t,arm):
            self.fork = t
            self.arm = torch.as_tensor(arm,device=self.device)
            i,a = self.player,self.arena
            rows = []
            for j in range(H):
                self.tick(t+j)
                own = wp.to_torch(a.cmd).view(-1,2)[i]
                own[:,0] *= 1.-2.*self.side
                flags = torch.stack((self.state[i,0], self.mode[i], self.state[i,7],
                    self.state[i,9], self.state[i,11], self.wing[i], self.avoid),1)
                rows.append(torch.cat((self.pose(),self.rivals_cmd(),own,flags),1))
            self.fork = None
            peak = wp.to_torch(a.peaks).clone()
            ok = (wp.to_torch(a.health)==0) & (wp.to_torch(a.active)>0)
            ok &= (wp.to_torch(a.data.overflow).int() & ~a._iteration_flags)==0
            ok &= (peak[0]<self.n*NCON) & (peak[1]<NJ) & ((peak[2].int() & ~a._iteration_flags)==0)
            terminal = torch.cat((wp.to_torch(a.data.qpos),wp.to_torch(a.data.qvel),
                                  self.state[i],self.h[0,i]),1)
            return (torch.stack(rows,1).cpu().numpy(),ok.cpu().numpy(),
                    terminal.cpu().numpy(),peak.cpu().numpy())
    return Early


def run(smoke=False):
    # Install before constructing any arena, model or cached sparse kernel.
    from strategy_v2.stable294_guarded import install
    engine = install()
    import torch
    import warp as wp
    from strategy_v2.mini_geometry import check_model
    from strategy_v2.feint_arena import config
    from strategy_v2.watch_collect import RIVALS

    path = OUT/"smoke" if smoke else OUT
    path.mkdir(parents=True,exist_ok=True)
    if any((path/name).exists() for name in ("manifest.json","data.npz","start.json")):
        raise FileExistsError(path)
    if not smoke and read(OUT/"design.json") != design():
        raise ValueError("Protocol changed")
    if list(RIVALS) != list(ROLES[:8]):
        raise ValueError(RIVALS)
    seed,layouts,times = (SEED+2000,1,(12,80)) if smoke else (SEED,BOARDS,TICKS)
    args = Namespace(name="early294",seed=seed,layouts=layouts,dr=False)
    pairs = [("read",r) for r in list(RIVALS)+["br2"]*4]
    n = len(pairs)*2*layouts
    meta = dict(protocol=design(),engine=engine,config=config(args,pairs),smoke=smoke)
    save(path/"start.json",meta)
    start = time.monotonic()
    g = collector()(n,shared_localization=True)
    cursor,parts,signatures = 0,[],[]
    with torch.no_grad(), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        check_model(g.arena.model)
        g.prepare_trial(layouts)
        for t in times:
            for j in range(cursor,t):
                g.tick(j)
            snap = g.snapshot()
            order = allocation(t,n)
            base = g.pose().cpu().numpy()
            runs = []
            for b in range(N+1):
                g.rewind(t,snap)
                runs.append(g.segment(t,order[:,b]))
                if not b:
                    signatures.append(g.signature)
                    entry = {k:v.cpu().numpy() for k,v in g.entry.items()}
                if g.signature != signatures[-1]:
                    raise RuntimeError("different pre-intervention input")
                print("early", t,b+1,"/",N+1,"elapsed",round(time.monotonic()-start,1),flush=True)
            pathlog,ok,terminal,peaks = [np.stack(col,axis=1 if k<3 else 0)
                                        for k,col in enumerate(zip(*runs))]
            y,ok,end = [canonical(v,order) for v in (pathlog,ok,terminal)]
            if not np.array_equal(y[:,:,0,9:11],np.repeat(y[:,:1,0,9:11],N+1,axis=1)):
                raise RuntimeError("simultaneous rival command mismatch")
            match = ((y[:,0]==y[:,-1]).all((1,2)) & (end[:,0]==end[:,-1]).all(1)
                     & (ok[:,0]==ok[:,-1]))
            if not match.all():
                raise RuntimeError(f"replay differences {int((~match).sum())} at {t}")
            identities = np.arange(n)
            parts.append(dict(**entry,y=y,valid=ok,base=base,replay=match,order=order,
                  tick=np.full(n,t),board=seed+(identities//2)%layouts,
                  role=identities//(2*layouts),side=identities%2))
            meta.setdefault("peaks",[]).append(peaks.tolist())
            cursor = t+H
            del snap,runs,terminal,pathlog
    data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    with (path/"data.npz").open("xb") as f:
        np.savez_compressed(f,**data)
    meta.update(sha=digest(path/"data.npz"),signatures=signatures,
                seconds=round(time.monotonic()-start,2),valid=int(data["valid"].sum()))
    save(path/"manifest.json",meta)
    print("healthy",meta["valid"],"/",data["valid"].size,"seconds",meta["seconds"])


def lock():
    OUT.mkdir(exist_ok=True,parents=True)
    path = OUT/"design.json"
    spec = design()
    if not path.exists():
        save(path,spec)
    if read(path) != spec:
        raise ValueError("existing plan differs")
    print("early294 lock",digest(path),flush=True)


if __name__ == "__main__":
    task, = sys.argv[1:]
    if task in ("lock","run"):
        lock()
        if task == "run":
            run()
    elif task == "smoke":
        run(smoke=True)
    else:
        raise SystemExit("lock | smoke | run")
