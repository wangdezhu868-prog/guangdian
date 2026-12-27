"""Blind terminal branches on the Mini. Truth and future outcomes are recorded only for supervision."""
import argparse,time
import torch,warp as wp
import numpy as np
from strategy_v2.end_collect import ROOT,RIVALS,config,read,save,digest,Tree,TIMES,sources,fingerprint
from strategy_v2.end_trigger import need_release
from strategy_v2.mini_geometry import install,check_model

OUT=ROOT/"results/watch"
SETS={"train":(18100000,False,64),"random":(18110000,True,64),
      "verify":(18200000,False,96),"dr":(18210000,True,96),"dry":(18300000,False,1)}
A=TIMES[0]
ARMS=["read","probe","direct","repeat"]
def frame(xp,hist,ctx):
    return xp.concatenate((hist[:,-1],ctx[:,6:10],ctx[:,12:34]),1)

def order(seed,n,k):
    return np.argsort(np.random.default_rng(seed+342).random((k,n)),axis=0)

class Watch(Tree):
    def gather(self,t,car,k,sums):
        row=frame(torch,self.hist,self.ctx[self.player])
        # These lists are distinct. The answer from the referee is never used for control.
        if t<A:
            self.prefix.append(row)
            self.truth.append(self.telemetry()[:,2:4].clone())
        else:
            self.latest=row
            self.status=self.telemetry()
            self.flag=need_release(self.state[self.player],self.now[self.player],k[self.player])
            self.phase=self.state[self.player,0].clone()
            self.is_fresh=(k[self.player,0]>=0)&(k[self.player,4]>=0)&(k[self.player,4]<.45)
    def decide(self,t,car,k,sums):
        self.first=torch.where(self.arm==3,0,self.arm)
        self.second=torch.zeros_like(self.first)
    def control(self,t,car,k,sums):
        if t<=A and t%4==0:self.gather(t,car,k,sums)
        if t==A:self.decide(t,car,k,sums)
        return super().control(t,car,k,sums)
    def before(self,tag):
        self.prefix=[]
        self.truth=[]
    def extra(self):
        return {}
    def finish_prefix(self):
        self.previous=torch.stack(self.prefix,1)
    def league(self,n):
        rival=(self.idx*2+1-self.side)[len(RIVALS)*2*n:]
        self.code[rival]=torch.tensor([4,5],device=self.device,dtype=self.code.dtype).repeat_interleave(2*n)
        self.assign()

def setup():
    return dict(geometry=install(),logic=sources(),source=digest(ROOT/"watch_collect.py"),
                trigger=digest(ROOT/"end_trigger.py"),rivals=list(RIVALS)+["read","press"])
@torch.no_grad()
def collect(tag,bot=Watch,labels=ARMS,metadata=None):
    meta=setup()
    seed,dr,n=SETS[tag]
    p=OUT/tag
    p.mkdir(exist_ok=True,parents=True)
    if (p/"data.npz").exists():raise FileExistsError(tag)
    pairs=[("read",r) for r in list(RIVALS)+["br2","br2"]]
    count=len(pairs)*2*n
    args=argparse.Namespace(name=tag,layouts=n,seed=seed,dr=dr)
    meta.update(config(args,pairs))
    meta.update(arms=labels,extra=metadata,role_order=list(RIVALS)+["read","press"],
        primary="Matched regulation only. Two final roles are self-play read and press. Ties linked to shared PPO separately.")
    allocation=order(seed,count,len(labels))
    save(p/"design.json",meta)
    g=bot(count,shared_localization=True)
    now=time.monotonic()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        check_model(g.arena.model)
        g.league(n)
        g.before(tag)
        for t in range(A):
            g.tick(t)
            if t in (249,499):print(tag,t,round(time.monotonic()-now,2),flush=True)
        g.finish_prefix()
        snap=g.snapshot()
        out=[]
        for i in range(len(labels)):
            g.rewind(A,snap)
            g.arm=torch.as_tensor(allocation[i],device=g.device)
            motion=[];react=[];stage=[]
            for t in range(A,g.arena.max_control_steps):
                g.tick(t)
                if t==A:
                    mark=fingerprint([g.latest,g.inputs,g.phase,g.status,g.rivals_cmd(),g.flag.int()])
                    if not i:
                        initial=mark;initial2=g.mark
                        seq=torch.cat([g.previous,g.latest[:,None]],1)
                        truth=torch.stack(g.truth+[g.status[:,2:4]],1)
                        assert seq.shape==(count,171,58) and torch.isfinite(seq).all()
                        root=dict(x=seq,truth=truth,stage=g.phase,eligible=g.flag,fresh=g.is_fresh,
                            base=g.status,raw=g.inputs,board=seed+(g.idx//2)%n,
                            role=g.idx//(2*n),side=g.side,**g.extra())
                    else:
                        assert initial==mark and initial2==g.mark
                    option=g.option.clone()
                stage.append(g.state[g.player,0].int())
                if t<A+40:motion.append(g.rivals_cmd())
                if t+1-A in (8,20,40,60,90,120):react.append(g.telemetry())
            result=g.result()
            out.append(dict(action=g.first,option=option,trajectory=torch.stack(react,1),
                       command=torch.stack(motion,1),sequence=torch.stack(stage,1),
                       **{k:result[k].clone() for k in ("points","regular","score","health","risk")}))
            print(tag,"pass",i,int(g.flag.sum()),round(time.monotonic()-now,2),flush=True)
        fields={k:torch.stack([r[k] for r in out]) for k in out[0]}
        data={k:v.detach().cpu().numpy() for k,v in dict(**root,**fields).items()}
    assert np.array_equal(data["base"][:,2:4],data["truth"][:,-1])
    np.savez_compressed(p/"data.npz",**data,allocation=allocation)
    meta.update(first_hash=initial,second_hash=initial2,sha=digest(p/"data.npz"),seconds=time.monotonic()-now)
    save(p/"manifest.json",meta)
if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("tag",choices=["train","random","dry"])
    collect(a.parse_args().tag)
