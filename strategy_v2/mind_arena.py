"""Collect matched policy counterfactuals for opponent command prediction."""
import argparse
from pathlib import Path
from time import monotonic

import torch
import warp as wp

from strategy_v2.feint_arena import Games,flat,config,digest,ROOT,save
from strategy_v2.arena_v2 import NCON,NJ
from strategy_v2.feint_motion import _steer
from strategy_v2.flow_features import encode
from strategy_v2.feint_plan import step
from strategy_v2.mind_features import features,prime,ACTIONS,HISTORY,WIDTH,HORIZONS

OUT=ROOT/"results"/"mind"
POOL=("read","bank","direct","press","chase","returner","draw","recall")
TIMES=(52,90,134,178,226,302,412,552)


class MindGames(Games):
    def init(self,args,pairs,external=False):
        super().init(args,pairs,external)
        self.hist=torch.zeros((self.n,HISTORY,WIDTH),device=self.device)
        self.records+=("hist",)
        self.force=None
        self.pick=torch.full_like(self.code,-1)
        self.pick[self.player]=0

    def control(self,t,car,k,sums):
        if self.force is not None:
            self.pick[self.player]=self.force
            prime(torch,self.pick,t*.15,car,k,self.teams,self.state)
            self.force=None
        return step(torch,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)

    # Like Games.handle, with an explicit local observation tap before selecting
    # the command. The referee collector below has no write path into control.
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
            f=features(torch,t*.15,self.ctx,self.now,car,k,flat(b._summary),self.teams,self.old,self.prev_cmd)
            self.hist.copy_(torch.roll(self.hist,-1,1))
            self.hist[:,-1]=f[self.player]
        act,flank=self.control(t,car,k,flat(b._summary))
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


    def telemetry(self):
        a=self.arena
        q=wp.to_torch(a.data.qpos)[:,:4].reshape(self.n,2,2)
        pos=q[self.idx,1-self.side]
        ox=torch.where(self.side==0,pos[:,0],3.-pos[:,0])
        return torch.cat((torch.stack((ox,pos[:,1]-1.),1),
            wp.to_torch(a.live_score).gather(1,self.order),
            wp.to_torch(a.foul_counts)[self.slots]),1)

    def rivals_cmd(self):
        v=wp.to_torch(self.arena.cmd).view(-1,2)[2*self.idx+1-self.side]
        return torch.stack((v[:,0]*(1.-2.*self.side),v[:,1]),1)

    def branch(self,t,a):
        self.force=a
        sums=[]
        log=[]
        for j in range(HORIZONS[-1]):
            self.tick(t+j)
            if j==0:
                hist=self.hist.clone()
            sums.append(self.rivals_cmd())
            if j+1 in HORIZONS:
                log.append(torch.cat((self.telemetry(),torch.stack(sums[-6:]).mean(0)),1))
        # arena.valid is written only by the 120 s referee. At a branch
        # checkpoint use live health, constraint capacity and overflow bits.
        arena=self.arena
        peaks=wp.to_torch(arena.peaks)
        ok=(wp.to_torch(arena.health)==0)&(wp.to_torch(arena.active)>0)
        ok &= (wp.to_torch(arena.data.overflow).int() & ~arena._iteration_flags)==0
        ok &= (peaks[0]<self.n*NCON) & (peaks[1]<NJ)
        return hist,torch.stack(log,1),ok


@torch.no_grad()
def collect(args):
    pairs=[("read",r) for r in POOL]
    dst=OUT/args.name
    dst.mkdir(exist_ok=True,parents=True)
    if (dst/"data.pt").exists():
        raise FileExistsError(dst)
    meta=config(args,pairs)
    times=TIMES if not args.smoke else (10,46)
    meta.update(arms=ACTIONS,horizons=HORIZONS,times=times,primary="paired opponent command and motion")
    for name in ("mind_arena","mind_features"):
        meta["sha256"]["strategy_v2/"+name+".py"]=digest(ROOT/(name+".py"))
    save(dst/"manifest.json",meta)
    n=2*args.layouts*len(pairs)
    g=MindGames(n,shared_localization=True)
    start=monotonic()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs)
        data=[]
        tick=0
        for i,t in enumerate(times):
            for j in range(tick,t):
                g.tick(j)
            tick=t
            initial=g.telemetry()
            snap=g.snapshot()
            outputs=[]
            for a in (*range(len(ACTIONS)),0):
                g.rewind(t,snap)
                hist,y,ok=g.branch(t,a)
                if not outputs:
                    ref=hist
                elif not torch.equal(ref,hist):
                    raise RuntimeError("fork inputs differ")
                outputs.append((y,ok))
            g.rewind(t,snap)
            del snap
            row=dict(history=ref,initial=initial,outcome=torch.stack([x[0] for x in outputs],1),
                     valid=torch.stack([x[1] for x in outputs],1),
                     board=(g.idx//2)%args.layouts+args.seed,role=g.idx//(2*args.layouts),
                     tick=torch.full_like(g.idx,t))
            data.append({k:v.cpu() for k,v in row.items()})
            print(args.name,"prefix",t,"worlds",n,"suffixes",(i+1)*n*len(outputs),
                  "seconds",round(monotonic()-start,1),flush=True)
        merged={k:torch.cat([d[k] for d in data]) for k in data[0]}
        torch.save(merged,dst/"data.pt")
        meta.update(sha_data=digest(dst/"data.pt"),seconds=round(monotonic()-start,2),worlds=n)
        save(dst/"manifest.json",meta)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--layouts",type=int,default=32)
    p.add_argument("--dr",action="store_true")
    p.add_argument("--smoke",action="store_true")
    collect(p.parse_args())
