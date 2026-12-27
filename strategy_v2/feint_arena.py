"""Bilateral local-observation self-play + paired external CUDA trials."""
import argparse
from itertools import combinations, product
import json
from time import monotonic

import torch
import warp as wp

from strategy_v2.closing import PROFILES
from strategy_v2.exit_rollout import Branches
from strategy_v2.feint_motion import _steer
from strategy_v2.feint_plan import step, POLICIES, WIDTH
from strategy_v2.flow_arena import OUT as FLOW, RIVALS, digest
from strategy_v2.flow_features import encode
from strategy_v2.flow_net import Step, Predictor, H
from strategy_v2.paired_review import ROOT, protocol, save

OUT = ROOT / "results" / "feint"
POOL = list(POLICIES[:9])
BANK = PROFILES["after20_bank4"]


def code(name):
    return POLICIES.index(name) if name in POLICIES else -1


def flat(a):
    return wp.to_torch(a).flatten(0, 1)


class Games(Branches):
    def init(self, args, pairs, external=False):
        args.opponents = [b if external else "br2" for a,b in pairs]
        self.prepare(args)
        self.fwd = self.skills.execute
        self.skills.execute = self.handle
        self.slots = self.idx, self.side
        self.player = 2*self.idx+self.side
        self.teams = torch.arange(self.n*2,device=self.device) % 2
        ids = torch.tensor([(code(a), -1 if external else code(b)) for a,b in pairs],device=self.device)
        self.code = ids.repeat_interleave(2*args.layouts,0).gather(1,self.order).flatten().int()
        self.assign()
        self.net = Step(Predictor()).cuda().eval()
        self.net.model.load_state_dict(torch.load(FLOW/"model.pt",map_location="cuda",weights_only=True))
        def zeros(*shape):
            return torch.zeros(*shape, device=self.device)
        self.h = zeros(1,self.n*2,H)
        self.state = zeros(self.n*2,WIDTH)
        self.age = zeros(self.n*2)
        self.last = zeros(self.n*2,2)
        self.vel = zeros(self.n*2,2)
        self.seen = zeros(self.n*2)-20
        self.prev_cmd = zeros(self.n*2,2)
        self.fresh = zeros(self.n*2).bool()
        self.intent, self.prev, self.flank = [wp.zeros((self.n,2), dtype=int,device=self.dev) for _ in range(3)]
        self.mode, self.old, self.wing = map(flat,(self.intent,self.prev,self.flank))
        self.records = ("h","state","age","last","vel","seen","prev_cmd","mode","old","wing","code")

    def assign(self):
        native = flat(self.skills.profile)
        native.copy_(torch.where(self.code<0, native, torch.where(self.code==0,BANK,0)))

    def snapshot(self):
        return self.checkpoint(),{name:getattr(self,name).clone() for name in self.records}

    def rewind(self,t,snapshot):
        self.restore(t,snapshot[0])
        for name,src in snapshot[1].items():
            getattr(self,name).copy_(src)
        self.assign()

    def tick(self,t):
        self.t = t
        cars = flat(self.arena.observe()[0])
        xy = cars[:,2:4]
        seen = cars[:,6]>.5
        gap = t-self.seen
        v = .55*(xy-self.last)/(.15*gap[:,None])+.45*self.vel
        v = torch.where((gap<=8)[:,None],v.clamp(-900,900),0.)
        self.last.copy_(torch.where(seen[:,None],xy,self.last))
        self.vel.copy_(torch.where(seen[:,None],v,self.vel))
        self.seen.copy_(torch.where(seen,t,self.seen))
        cars[:,4:6] = torch.where(seen[:,None],v,0.)
        super().tick(t)

    def handle(self,cars,kin,ticks,active,mask,chosen,switch,cmd):
        b,t = self.skills,self.t
        self.old.copy_(self.mode)
        car,k = flat(cars),flat(kin)
        if t%2==0:
            self.fresh.fill_(t==0 or (t*3)//4 != ((t-1)*3)//4)
            proxy = torch.where(self.old>=6,torch.where(self.old==9,2,4),self.old.clamp(min=0))
            pieces,self.ctx = encode(torch,flat(self.belief.tracks),flat(self.obs_gpu),flat(b.best_route),
                                     car,k,self.teams,proxy,self.age,self.prev_cmd,self.fresh)
            self.now,self.future,hidden = self.net(pieces,self.ctx,self.h)
            self.h.copy_(hidden)
        act,flank = step(torch,self.code,t*.15,self.ctx,self.now,self.future,car,k,
                        flat(b._summary),self.teams,self.state)
        self.mode.copy_(act)
        self.wing.copy_(flank)
        self.age.copy_(torch.where(self.old!=self.mode,0.,self.age)+.15)
        wp.launch(_steer,(self.n,2),[cars,kin,t*.15,self.intent,self.prev,self.flank,b.exec_skill,
            b.exec_phase,b.exec_meta,b.exec_stall,b.best_aff,b.best_route,b.best_pphase,chosen,switch],device=self.dev)
        self.fwd(cars,kin,ticks,active,mask,chosen,switch,cmd)
        xy = wp.to_torch(cmd).view(-1,2)
        xy.masked_fill_((self.mode==1)[:,None],0.)
        self.prev_cmd.copy_(xy)
        return cmd

    def result(self,gold=None):
        if gold is None:
            gold = dict(winner=[-1]*self.n,valid=[True]*self.n)
        r = self.end(gold)
        return dict(points=r["points"], score=r["score"], risk=r["risk"],
                    health=r["health"],regular=wp.to_torch(self.arena.winner).clone(),
                    state=self.state[self.player],opponent=self.state[2*self.idx+1-self.side])


def config(args,pairs):
    data = protocol()
    data.update(first_seed=args.seed,seed=args.seed,layouts=args.layouts,dr=args.dr,pairs=pairs,device=torch.cuda.get_device_name(),
                opponents=list(dict.fromkeys(b for _,b in pairs)),models=["br2","flow"],
                primary="Paired points, regulation draws half for self-play, shared gold for external",
                sensors="shared pose, rival velocities from differenced observations for both",
                order="pair, board, red then white; state and score candidate first, regular winner global")
    for name in ("feint_arena","feint_motion","feint_plan","flow_net","flow_features","exit_rollout","closing"):
        data["sha256"]["strategy_v2/"+name+".py"] = digest(ROOT/(name+".py"))
    data["sha256"]["strategy_v2/results/flow/model.pt"] = digest(FLOW/"model.pt")
    return data


def gold_data(tag,args,config):
    root = OUT/(tag+"_gold")
    info = json.loads((root/"manifest.json").read_text("utf8"))
    expected = dict(first_seed=args.seed,opponents=RIVALS,dr=args.dr,layouts=args.layouts,golden=True,models=["ppo"])
    if any(info[k]!=v for k,v in expected.items()):
        raise ValueError("gold protocol mismatch")
    for k,v in info["sha256"].items():
        if digest(ROOT.parent/k)!=v:
            raise ValueError(k)
    config.update(gold=tag,gold_sha256=digest(root/"ppo.json"))
    data = json.loads((root/"ppo.json").read_text("utf8"))
    return {k:data[k]*len(args.arms) for k in ("winner","valid")}


@torch.no_grad()
def run(args):
    out = OUT/args.name
    out.mkdir(parents=True,exist_ok=True)
    if (out/"games.json").exists():
        raise FileExistsError(out)
    pairs = list(product(args.arms,RIVALS) if args.gold else combinations(args.arms,2))
    setup = config(args,pairs)
    gold = gold_data(args.gold,args,setup) if args.gold else None
    save(out/"manifest.json",setup)
    t0 = monotonic()
    runner = Games(len(pairs)*args.layouts*2,shared_localization=True)
    print(args.name,runner.n,"worlds",setup["device"],flush=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
        runner.init(args,pairs,external=bool(args.gold))
        for t in range(runner.arena.max_control_steps):
            runner.tick(t)
            if t in (159,399,639):
                torch.cuda.synchronize()
                print(args.name,t+1,"ticks",round(monotonic()-t0,1),"s",flush=True)
        result = runner.result(gold)
        data = {k:v.tolist() for k,v in result.items()}
        data["seconds"]=round(monotonic()-t0,2)
        save(out/"games.json",data)
        p = result["points"]
        print(args.name, "n, invalid, points, seconds",runner.n,int((p<0).sum()),float(p[p>=0].mean()),
              data["seconds"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--layouts",type=int,default=8)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--gold")
    parser.add_argument("--arms",nargs="+",choices=POLICIES,default=POOL)
    parser.add_argument("--dr",action="store_true")
    run(parser.parse_args())
