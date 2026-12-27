"""Four-way live continuations. CPU-only until worker() installs the guarded arena.
Use a fresh pinned worker via python -B -m strategy_v2.shift294_trial all.
"""
from argparse import Namespace
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from strategy_v2.early294_trial import ROLES,TICKS,H,collector,canonical
from strategy_v2.pulse_data import ROOT,read,digest,save

OUT = ROOT/"results/shift294"
PLAN = OUT/"plan.json"
SEAL = OUT/"seal.json"
SETS = {"fixed":(47000000,False,24),"noise":(47010000,True,24)}
ARMS = ("whole","early_tree","anticipate","replay")
LATE = (680,700,740)
ALL = TICKS+LATE
STEPS = 800-TICKS[0]
FIELDS = ("rival_x","rival_y","own_goal","other_goal","ram","pin","restart",
          "x","y","rival_cmd_x","rival_cmd_y","cmd_x","cmd_y","stage","intent",
          "draw_hits","recall_hits","switches","flank","avoidance")


def protocol():
    names = ("shift294_trial","shift294_eval","shift294_check","early294_trial","early294_fit","both294",
             "reserve_backward","reserve_tree","reserve_inputs","relay_tree","pulse_forest",
             "relay_rules","watch_alt","end_actions","watch_rule","lanes_motion","pulse_data",
             "strategy_trials","arena_v2","mind_arena","mind_features","feint_motion",
             "feint_arena","feint_plan","closing","flow_net","flow_features","mini_geometry",
             "stable294_engine","stable294_guarded","stable294_rows","stable294_capacity",
             "exit_rollout","match_runner","skills","belief","opponent_model","paired_review",
             "legacy_adapter","obs_builder","hysteresis_switcher","policy_net","lanes_live")
    files = [name+".py" for name in names] + ["anticipate294.py","results/anticipate294/plan.json",
        "../win_lab/device_arena.py","../win_lab/device_policy.py","../win_lab/warp_match.py",
        "results/early294/design.json","results/flow/model.pt","results/pulse/model/extra.npz",
        "results/pulse/model/trees.json","results/reserve/model/back.json",
        "results/reserve/model/back_greedy.npz","results/reserve/model/back_late.npz",
        "results/ppo_generalist/policy_best.pt","results/psro_league/br_round_2/policy_best.pt",
        "results/psro_league/br_round_3/policy_best.pt"]
    ids = [s+i+j for s,_,n in SETS.values() for i in range(n) for j in (0,800000)]
    if len(set(ids))!=len(ids) or not all(47000000<=k<48000000 for k in ids):
        raise ValueError("board collision or outside assigned range")
    return dict(arms=list(ARMS),sets={k:list(v) for k,v in SETS.items()},roles=list(ROLES),
          fields=list(FIELDS),ticks=list(ALL),dt=.15,files={f:digest(ROOT/f) for f in files},
          operation="Per-world random rewind order with a common 36s initial state. Replay target "
          "rotates by board, same across all sides and rivals. Full per-tick qpos, qvel and command "
          "checks. Additional equal-history checks between active policies. Replay is never a sample.",
          decision="At 36/60/90s choose with current local history and own plan. Apply the existing "
          "early294 branch for 64 ticks after each positive decision. No protection if skipped. "
          "All four arms use whole294 at 102/105/111, computed live on the actual ancestor.",
          outcome="External 8 roles. Final wins include actual shared PPO gold only on regulation "
          "draws. No win for unresolved gold. Match alert includes gold only when played. "
          "Internal 4 roles use regulation only. Retain restart incidents.",
          primary="Both policies vs whole, all valid in matched four arms. Pool fixed and noise "
          "using board-stratified bootstrap 16384 replicates, Bonferroni 97.5% two-sided interval "
          "per comparison. Require lower >0 and no increase in alert games or replay discrepancy. "
          "Pair-specific healthy, separate domains, regular-only and internal secondary.",
          models="Link exact early294 and anticipate294 artifacts before any deployment samples.")


def seal():
    files = ("anticipate294.py","results/anticipate294/plan.json","results/anticipate294/model.onnx",
             "results/anticipate294/model.json","results/early294/manifest.json",
             "results/early294/value.npz","results/early294/response.npz",
             "results/early294/summary.json")
    if read(PLAN)!=protocol():
        raise ValueError("design changed")
    linked = {f:digest(ROOT/f) for f in files}
    tree = read(ROOT/files[-1])
    if (tree["fit_value"]["weight_sha"]!=linked[files[-3]] or
        tree["fit_response"]["weight_sha"]!=linked[files[-2]] or
        tree["data_sha"]!=read(ROOT/files[4])["sha"]):
        raise ValueError("wrong paired archive or tree")
    ant = read(ROOT/files[3])
    if ant["protocol"]!=linked[files[1]] or ant["onnx"]!=linked[files[2]]:
        raise ValueError("unmatched anticipate model")
    return dict(plan=digest(PLAN),files=linked)


def bind(path,contents):
    OUT.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        save(path,contents)
    if read(path)!=contents:
        raise ValueError("changed "+str(path))
    print(path.name,digest(path),flush=True)


def layout(tag):
    seed,_,n = SETS[tag]
    i = np.arange(n*2*len(ROLES))
    order = np.random.default_rng(seed+81).random((len(i),4)).argsort(axis=1)
    role = i//(2*n)
    off = i//2%n
    replicate = off%3
    if any((np.bincount(replicate[role==r])!=2*n//3).any() for r in range(len(ROLES))):
        raise ValueError("unbalanced replay")
    return dict(board=seed+off,role=role,side=i%2,repeat=replicate,order=order)


def decide(x,plan):
    """No board index, physical state, opponent, referee or branch index as features."""
    from strategy_v2.early294_fit import predict
    from strategy_v2.anticipate294 import predict as forecast
    tree = predict(x,plan)[0]
    net = forecast(x,plan)
    for y in (tree,net):
        if (y.shape!=(len(x),) or y.dtype.kind not in "iu" or
            not np.isin(y,np.arange(5)).all() or (y[x[:,-1,6]<.5]!=0).any()):
            raise ValueError("illegal learned intervention")
    return np.column_stack((np.zeros_like(tree),tree,net))


class Whole:
    """Exactly the frozen greedy whole294 schedule, evaluated on this player's trajectory."""
    def __init__(self):
        from strategy_v2.pulse_forest import load
        from strategy_v2.reserve_backward import restore
        self.pulse = load()
        self.back = [restore(v) for v in ("greedy","late")]

    def begin(self,series,stage,fresh):
        from strategy_v2.pulse_forest import predict
        from strategy_v2.relay_rules import release
        return release(series,stage,fresh,predict(series,self.pulse)[:,:2])

    def next(self,x,tracks,side,stage,first,second,fresh,late):
        from strategy_v2.reserve_inputs import features
        from strategy_v2.reserve_backward import design,infer,select
        xx,p,h = features(x,tracks,side,stage,first,second,late)
        score = infer(design(dict(x=xx,p=p,h=h)),self.back[int(late)])
        if not np.isfinite(score).all() or (score[:,0]!=0).any():
            raise ValueError("invalid whole294 score")
        return select(score,fresh)


def inspector():
    import torch
    import warp as wp
    from strategy_v2.watch_rule import row
    from strategy_v2.lanes_motion import fresh
    from strategy_v2.end_actions import intervene
    from strategy_v2.feint_arena import flat
    from strategy_v2.feint_plan import step

    def cpu(z):
        return z.detach().cpu().numpy().copy()

    class Shift(collector()):
        def start(self,n):
            self.prepare_trial(n)
            self.closer = Whole()
            self.series = torch.zeros((self.n,171,58),device=self.device)
            self.short = torch.zeros_like(self.tape)
            self.records += ("series","short")
            self.sides = cpu(self.side)
            self.ref = torch.zeros((STEPS,self.n,204),device=self.device)
            self.bad = torch.zeros_like(self.side,dtype=torch.bool)
            self.seen_once = np.zeros(self.n,bool)

        def control(self,t,car,k,sums):
            i = self.player
            if t<=680 and t%4==0:
                current = row(torch,self.hist,self.ctx[i])
                self.series[:,t//4] = current
            if t<680:
                if t in TICKS:
                    self.fork = t
                    x = cpu(torch.cat((self.tape[:,1:],current[:,None]),1))
                    plan = cpu(self.state[i])
                    proposed = decide(x,plan)
                    action = proposed[np.arange(self.n),self.policy]
                    ready = cpu(fresh(k[i]))
                    self.arm = torch.as_tensor(action,device=self.device)
                    self.sequence.append(action)
                    self.samples.append((x,plan,proposed))
                    self.ready.append(ready)
                elif t-H in TICKS:
                    self.fork = None
                mode,wing = super().control(t,car,k,sums)
                if t in TICKS:
                    if not (torch.equal(self.tape,self.series[:,t//4-10:t//4+1]) and
                            torch.equal(self.release,self.arm>0)):
                        raise ValueError("history or activation mismatch")
                    if t==TICKS[0]:
                        self.mark = self.signature
                return mode,wing

            if t<=740 and t%2==0:
                self.short.copy_(self.short.roll(-1,1))
                self.short[:,-1] = row(torch,self.hist,self.ctx[i])
            if t not in LATE:
                return step(torch,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,
                            self.teams,self.state)
            stage,ok = cpu(self.state[i,0]),cpu(fresh(k[i]))
            self.ready.append(ok)
            if t==680:
                # Late-game velocity protection starts afresh, exactly as in reserve_arena.
                self.fork = -1
                self.release = torch.zeros_like(self.side,dtype=torch.bool)
                act = self.closer.begin(cpu(self.series),stage,ok)
            else:
                second = self.sequence[4] if t==740 else np.zeros_like(self.policy)
                act = self.closer.next(cpu(self.short),cpu(flat(self.belief.tracks)[i]),
                    self.sides,stage,self.sequence[3],second,ok,t==740)
            if (act[~ok]!=0).any() or not np.isin(act,(0,1,2)).all():
                raise ValueError("invalid terminal action")
            self.sequence.append(act)
            full = torch.zeros_like(self.code)
            full[i] = torch.as_tensor(act,dtype=full.dtype,device=self.device)
            self.release.logical_or_(full[i]>0)
            mode,wing,_ = intervene(torch,int(t!=680),full,self.code,t*.15,self.ctx,self.now,
                                    self.future,car,k,sums,self.teams,self.state)
            return mode,wing

        def path(self,arm,replicate):
            target = (arm==3)|(arm==replicate)
            write = torch.as_tensor(target&~self.seen_once,device=self.device)
            compare = torch.as_tensor(target&self.seen_once,device=self.device)
            self.seen_once |= target
            self.policy = np.where(arm==3,replicate,arm)
            self.fork = None
            self.sequence,self.samples,self.ready = [],[],[]
            i,a = self.player,self.arena
            tape = []
            for j in range(STEPS):
                t = TICKS[0]+j
                self.tick(t)
                raw = torch.cat((wp.to_torch(a.data.qpos),wp.to_torch(a.data.qvel),
                                 wp.to_torch(a.cmd).reshape(self.n,4)),1)
                saved = self.ref[j]
                saved.copy_(torch.where(write[:,None],raw,saved))
                self.bad.logical_or_(compare & (saved!=raw).any(1))
                own = wp.to_torch(a.cmd).view(-1,2)[i]
                own[:,0] *= 1.-2.*self.side
                adjust = self.avoid if self.fork is not None else torch.zeros_like(self.side)
                flags = torch.stack((self.state[i,0],self.mode[i],self.state[i,7],
                    self.state[i,9],self.state[i,11],self.wing[i],adjust),1)
                tape.append(torch.cat((self.pose(),self.rivals_cmd(),own,flags),1))
            at_stop = cpu(wp.to_torch(a.live_score).gather(1,self.order))
            res = self.result()
            x,plan,proposed = [np.stack(v,1) for v in zip(*self.samples)]
            return dict(x=x,plan=plan,proposed=proposed,actual=self.policy,at_stop=at_stop,
                  action=np.stack(self.sequence,1),fresh=np.stack(self.ready,1),
                  y=cpu(torch.stack(tape,1)),fouls=cpu(wp.to_torch(a.foul_counts)),
                  settled=cpu(wp.to_torch(a.settled_q)),speed=cpu(wp.to_torch(a.last_speed)),
                  stats=cpu(wp.to_torch(a.stats)),valid=cpu(wp.to_torch(a.valid)).astype(bool),
                  overflow=cpu(wp.to_torch(a.data.overflow)),
                  **{k:cpu(res[k]) for k in ("points","regular","score","risk","health","state","opponent")})
    return Shift


def worker(kind,tag):
    if read(SEAL)!=seal():
        raise ValueError("model seal changed")
    from strategy_v2.stable294_guarded import install
    engine = install()
    import torch
    import warp as wp
    from strategy_v2.feint_arena import config
    from strategy_v2.mini_geometry import check_model
    from strategy_v2.strategy_trials import trial,MatchRunner,ClosingSkills
    from strategy_v2.shift294_eval import inspect

    seed,dr,n = SETS[tag]
    path = OUT/tag
    path.mkdir(exist_ok=True,parents=True)
    header = path/(kind+"_start.json")
    if header.exists():
        raise FileExistsError(header)
    pairs = [("read",r) for r in list(ROLES[:8])+["br2"]*4]
    args = Namespace(seed=seed,layouts=n,name=tag,dr=dr)
    count = (8 if kind=="gold" else 12)*2*n
    meta = dict(engine=engine,sha=digest(SEAL),tag=tag,kind=kind,
                config=config(args,pairs[:8] if kind=="gold" else pairs))
    save(header,meta)
    start = time.monotonic()
    def log(*x):
        print("shift",tag,kind,*x,"elapsed",round(time.monotonic()-start,2),flush=True)
    with torch.no_grad():
        if kind=="gold":
            g = MatchRunner(count,shared_localization=True)
            g.skills = ClosingSkills(count)
            check_model(g.arena.model)
            z = trial(g,["ppo"],list(ROLES[:8]),seed,n,True,dr)
            gold = {k:np.asarray(v) for k,v in z.items()}
            gold.update(board=g.arena.seeds.numpy().copy(),peaks=g.arena.peaks.numpy().copy(),
                        overflow=g.arena.data.overflow.numpy().copy())
            if not np.array_equal(gold["board"],layout(tag)["board"][:count]+800000):
                raise ValueError("gold board")
            data = gold
            meta.update(policy="ppo",opponents=list(ROLES[:8]),seed=seed+800000,
                        sensors="candidate camera, opponent lidar")
            log("healthy",int(np.sum(data["valid"])),count)
        else:
            d = layout(tag)
            g = inspector()(count,shared_localization=True)
            with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
                g.init(args,pairs,external=True)
                check_model(g.arena.model)
                g.start(n)
                for t in range(TICKS[0]):
                    g.tick(t)
                snap = g.snapshot()
                data = dict(**d,origin=g.pose().cpu().numpy(),
                     dr=wp.to_torch(g.arena.dr_params).cpu().numpy(),
                     delay=wp.to_torch(g.arena.dr_delay).cpu().numpy(),
                     q0=wp.to_torch(g.arena.q0).cpu().numpy(),
                     color=wp.to_torch(g.arena._colors).cpu().numpy(),
                     value=wp.to_torch(g.arena._values).cpu().numpy())
                if not np.array_equal(data["board"],g.arena.seeds.numpy()):
                    raise ValueError("regular board order")
                log("shared 36s prefix")
                runs,peaks = [],[]
                for j in range(4):
                    g.rewind(TICKS[0],snap)
                    one = g.path(d["order"][:,j],d["repeat"])
                    peaks.append(g.arena.peaks.numpy().tolist())
                    if j==0:
                        meta["signature"] = g.mark
                    if g.mark!=meta["signature"]:
                        raise RuntimeError("unequal pre-control state")
                    runs.append(one)
                    log("arm",j+1,"healthy",int(one["valid"].sum()),count)
                data["raw_match"] = (~g.bad).cpu().numpy()
                data["peaks"] = np.array(peaks)
                for key in tuple(runs[0]):
                    data[key] = canonical(np.stack([v.pop(key) for v in runs],1),d["order"])
            report = inspect(tag,data)
            meta.update(replay=report)
            log("replay",report)
    archive = path/(kind+".npz")
    with archive.open("xb") as f:
        np.savez_compressed(f,**data)
    meta.update(data_sha=digest(archive),seconds=round(time.monotonic()-start,3))
    save(path/(kind+".json"),meta)
    log("done")


def main():
    task, = sys.argv[1:]
    if task in ("plan","seal","all"):
        bind(PLAN,protocol())
        if task=="plan":
            return
        bind(SEAL,seal())
        if task=="seal":
            return
        for tag in SETS:
            for k in ("play","gold"):
                subprocess.run([sys.executable,"-B","-m","strategy_v2.shift294_trial",k+"-"+tag],
                               check=True)
        subprocess.run([sys.executable,"-B","-m","strategy_v2.shift294_eval"],check=True)
    else:
        kind,tag = task.split("-")
        if kind not in ("play","gold") or tag not in SETS:
            raise ValueError(task)
        worker(kind,tag)


if __name__=="__main__":
    main()
