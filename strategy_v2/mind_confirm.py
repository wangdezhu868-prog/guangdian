"""Fresh confirmation of the exploratory gate signal, with a direct ablation."""
from pathlib import Path
from time import monotonic
import argparse
import json
import torch
import warp as wp

from strategy_v2.feint_plan import step
from strategy_v2.feint_report import comparison,summary
from strategy_v2.feint_arena import ROOT,digest,config,save,RIVALS
from strategy_v2.mind_eval import League,OUT

ARMS=["read","gate","direct"]
SEEDS={"confirm":16300000,"confirm_dr":16310000}
N=16


class Confirm(League):
    def control(self,t,car,k,sums):
        index=self.player[-self.n//3:]
        original=self.state[index]
        mode,wing=super().control(t,car,k,sums)
        a,b=step(torch,torch.ones_like(index),t*.15,self.ctx[index],self.now[index],self.future[index],
                 car[index],k[index],sums[index],self.teams[index],original)
        self.state[index]=original
        mode[index]=a.int()
        wing[index]=b.int()
        return mode,wing


def freeze():
    dst=OUT/"confirm_plan.json"
    if dst.exists() or any((OUT/k).exists() for k in SEEDS):
        raise FileExistsError(dst)
    sources=[Path(__file__),ROOT/"mind_eval.py",ROOT/"mind_net.py",ROOT/"mind_arena.py",
             ROOT/"mind_features.py",ROOT/"mind_plan.py",ROOT/"feint_plan.py",OUT/"model"/"ensemble.pt"]
    save(dst,dict(primary="gate vs read: final win rate on common color pairs",secondary="gate vs direct",
                  selection=digest(OUT/"report.json"),seeds=SEEDS,layouts=N,arms=ARMS,
                  sources={s.relative_to(ROOT).as_posix():digest(s) for s in sources}))


@torch.no_grad()
def run(tag):
    m=json.loads((OUT/"confirm_plan.json").read_text("utf8"))
    if any(digest(ROOT/k)!=v for k,v in m["sources"].items()):
        raise ValueError("confirmation source changed")
    args=argparse.Namespace(name=tag,seed=SEEDS[tag],layouts=N,dr=tag.endswith("_dr"))
    src=OUT/(tag+"_gold")
    setup=json.loads((src/"manifest.json").read_text("utf8"))
    if any(setup[k]!=v for k,v in dict(golden=True,models=["ppo"],opponents=RIVALS,
                                      first_seed=args.seed,layouts=N,dr=args.dr).items()):
        raise ValueError("gold mismatch")
    if any(digest(ROOT.parent/k)!=v for k,v in setup["sha256"].items()):
        raise ValueError("changed gold")
    raw=json.loads((src/"ppo.json").read_text("utf8"))
    gold={k:raw[k]*len(ARMS) for k in ("winner","valid")}
    out=OUT/tag
    out.mkdir(exist_ok=True)
    if (out/"games.json").exists():
        raise FileExistsError(out)
    pairs=[(a,b) for a in ARMS for b in RIVALS]
    meta=config(args,pairs)
    meta.update(protocol=digest(OUT/"confirm_plan.json"),gold=digest(src/"ppo.json"),
                primary=m["primary"],profiles=ARMS)
    save(out/"manifest.json",meta)
    start=monotonic()
    g=Confirm(len(pairs)*N*2,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.start(args,[("read" if k=="direct" else k,r) for k,r in pairs],True)
        for t in range(800):
            g.tick(t)
            if t%200==199:
                torch.cuda.synchronize()
                print(tag,t+1,round(monotonic()-start,1),flush=True)
        results={k:v.tolist() for k,v in g.result(gold).items()}
        results.update(seconds=round(monotonic()-start,2),gate_counts=g.memory[g.n//3:2*g.n//3].tolist())
        save(out/"games.json",results)


def report():
    blocks=[]
    for tag in SEEDS:
        d=json.loads((OUT/tag/"games.json").read_text("utf8"))
        def get(key):
            value=torch.tensor(d[key],device="cuda")
            return value.reshape(3,-1,*value.shape[1:])
        p=get("points").float()
        p[p<0]=float("nan")
        blocks.append(dict(n=N,arms=ARMS,p=p,risk=get("risk"),reg=get("regular")))
    result={}
    for name,ds in (("confirm",blocks[:1]),("confirm_dr",blocks[1:]),("combined",blocks)):
        arms={}
        for i,k in enumerate(ARMS):
            arms[k]=summary(*(torch.cat([a[metric][i] for a in ds]) for metric in ("p","risk","reg")))
        result[name]=dict(arms=arms,gate_read=comparison(ds,"gate","read"),
                          gate_direct=comparison(ds,"gate","direct"))
        print(name,[(k,v["wins"],v["valid"]) for k,v in arms.items()],result[name]["gate_read"]["wins_only"])
    save(OUT/"confirm_report.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze",*SEEDS,"report"])
    a=p.parse_args().action
    if a=="freeze":
        freeze()
    elif a=="report":
        report()
    else:
        run(a)
