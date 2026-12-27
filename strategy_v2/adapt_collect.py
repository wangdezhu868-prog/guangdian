"""Collect contiguous local prefixes and matched six-action suffixes.
Offline labels may use simulator commands. No labels or policy IDs reach control.
"""
import argparse
from time import monotonic
from pathlib import Path
import torch
import warp as wp
from strategy_v2.mind_arena import MindGames,ACTIONS,HORIZONS
from strategy_v2.feint_arena import ROOT,RIVALS,save,digest,config
from strategy_v2.gain_arena import check

OUT=ROOT/"results"/"adapt"
CONFIG={"normal":(16700000,32,False),"random":(16710000,32,True),"smoke":(16699000,1,True)}
TIMES=(134,176,224,296,376,472,632)
class Collector(MindGames):
    """Store accessible information before choosing our next action."""
    def control(self,t,car,k,sums):
        if t%2==0 and not self.fork:
            self.tape[:,t//2]=self.hist[:,-1]
        return super().control(t,car,k,sums)

@torch.no_grad()
def collect(tag):
    check()
    seed,n,dr=CONFIG[tag]
    args=argparse.Namespace(name=tag,seed=seed,layouts=n,dr=dr)
    times=(20,42) if tag=="smoke" else TIMES
    dst=OUT/tag
    dst.mkdir(parents=True,exist_ok=True)
    if (dst/"data.pt").is_file():raise FileExistsError(dst)
    pairs=[("read",r) for r in RIVALS]
    meta=config(args,pairs)
    meta.update(arms=ACTIONS,times=times,horizons=HORIZONS,collector=digest(Path(__file__)),
        sensor="Only width-32 features every 300 ms. Opponent ID, future commands, positions and referee data are labels.",
        holdout="Layouts grouped before splitting. mod 8: 0..5 train, 6 validation, 7 holdout. No board or color crosses.")
    save(dst/"manifest.json",meta)
    m=2*len(pairs)*n
    g=Collector(m,shared_localization=True)
    start=monotonic()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        assert (g.code[2*g.idx+1-g.side]==-1).all()
        ticks=times[-1]+HORIZONS[-1]
        g.tape=torch.zeros(m,ticks//2,32,device=g.device)
        command=torch.zeros(m,ticks,2,device=g.device)
        prefix_valid=torch.zeros(m,ticks//2,device=g.device,dtype=torch.bool)
        g.fork=False
        tick=0
        records=[]
        def live(j):
            g.tick(j)
            command[:,j]=g.rivals_cmd()
            if j%2==0:
                prefix_valid[:,j//2]=(wp.to_torch(g.arena.health)==0)&(wp.to_torch(g.arena.active)>0)
        for t in times:
            for j in range(tick,t):live(j)
            tick=t
            initial=g.telemetry()
            snap=g.snapshot()
            outputs=[]
            g.fork=True
            for a in (*range(len(ACTIONS)),0):
                g.rewind(t,snap)
                hist,y,ok=g.branch(t,a)
                if not outputs:ref=hist
                else:assert torch.equal(ref,hist)
                outputs.append((y,ok))
            g.rewind(t,snap)
            g.fork=False
            del snap
            row=dict(history=ref,initial=initial,outcome=torch.stack([x[0] for x in outputs],1),
                     valid=torch.stack([x[1] for x in outputs],1))
            records.append(row)
            print(tag,"prefix",t,"worlds",m,"suffixes",len(records)*m*len(outputs),
                  "seconds",round(monotonic()-start,1),flush=True)
        for j in range(tick,ticks):live(j)
        merged={k:torch.stack([d[k] for d in records],1) for k in records[0]}
        for i,t in enumerate(times):
            assert torch.equal(merged["history"][:,i],g.tape[:,t//2-7:t//2+1])
        merged.update(tape=g.tape,commands=command,good=prefix_valid,
                      board=(g.idx//2)%n+seed,role=g.idx//(2*n),tick=torch.tensor(times))
        for k in ("tape","outcome","commands"):assert torch.isfinite(merged[k]).all()
        torch.save({k:t.cpu() for k,t in merged.items()},dst/"data.pt")
    meta.update(worlds=m,sha_data=digest(dst/"data.pt"),seconds=round(monotonic()-start,2))
    save(dst/"manifest.json",meta)
    print("done",tag,m,meta["seconds"])

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tag",choices=CONFIG)
    collect(cli.parse_args().tag)
