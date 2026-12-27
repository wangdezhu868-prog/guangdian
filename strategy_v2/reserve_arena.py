"""Joint decision tree. Every continuation starts from the same parent state."""
import sys,time
from argparse import Namespace
import torch,warp as wp
import numpy as np
from strategy_v2.reserve_protocol import base,OUT,LOCK,ROSTER,SETS,protocol,digest,read,save,ROOT
from strategy_v2.relay_arena import qmm,predict,load,intervene,row
from strategy_v2.relay_rules import release
from strategy_v2.feint_arena import flat
A,B,C,END=680,700,740,800

def order(seed,n):
    # Only the unchanged parent has four children. Shuffle it within each
    # rewind group, then counterbalance the two equally sized active parents.
    a=np.vstack([np.zeros(n,dtype=np.int64),1+base.order(seed,n,2)])
    b=[base.order(seed+100+i,n,4 if i==0 else 3) for i in range(3)]
    index=np.concatenate([np.where(children==3,9,3*a[i]+children) for i,children in enumerate(b)])
    assert np.array_equal(np.sort(index,axis=0),np.broadcast_to(np.arange(10)[:,None],index.shape))
    return a,b
def discs(g,v):
    return wp.to_torch(v)[:,4:].reshape(g.n,32,3)[:,:,:2].clone()

class Reserve(base.Run):
    def before(self,n):
        super().before(n)
        self.window=torch.zeros((self.n,11,58),device=self.device)
        self.records+=("window",)

    def control(self,t,car,k,sums):
        i=self.player
        if A<=t<=C and t%2==0:
            r=row(torch,self.hist,self.ctx[i])
            self.window.copy_(torch.roll(self.window,-1,1))
            self.window[:,-1]=r
        if t==A:
            self.tape[:,-1]=r
            x=self.tape.cpu().numpy()
            d=predict(x,self.forest)[:,:2]
            a=release(x,self.state[i,0].cpu().numpy(),base.fresh(k[i]).cpu().numpy(),d)
            self.offer=torch.as_tensor(a,device=self.device)
            self.gain=torch.as_tensor(d,device=self.device)
        if t not in (B,C):return super().control(t,car,k,sums)
        good=base.fresh(k[i])
        self.signature=base.fingerprint([self.window,self.hist,car,k,sums,self.state,self.h,self.now,self.future,
            self.prev_cmd,self.released.int(),wp.to_torch(self.arena.data.qpos),wp.to_torch(self.arena.data.qvel)]
            +[h for _,_,h in self.nets])
        decision=torch.where(good&(self.branch<3),self.branch,0)
        self.frame=dict(x=self.window.clone(),tracks=flat(self.belief.tracks)[i].clone(),stage=self.state[i,0].clone(),ready=good,act=decision,
             info=self.telemetry(),position=discs(self,self.arena.data.qpos))
        self.released.logical_or_(decision>0)
        full=torch.zeros_like(self.code)
        full[i]=decision.int()
        a,b,j=intervene(torch,1,full,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)
        self.frame["option"]=j[i].clone()
        return a,b

    def part(self,start,end,allocation=None):
        if allocation is not None:self.branch=torch.as_tensor(allocation,device=self.device)
        positions=[];cmd=[];phases=[];motion=[]
        for t in range(start,end):
            self.tick(t)
            if t==start:
                mark=(self.mark if start==A else self.signature)+":"+base.fingerprint([self.rivals_cmd()])
                d=self.entry.copy() if start==A else self.frame.copy()
            if t-start<40:cmd.append(self.rivals_cmd())
            if (t+1-start)%4==0:positions.append(qmm(self))
            phases.append(self.state[self.player,0].byte())
            motion.append(torch.cat((self.trace,self.vchange[:,None].float()),1))
        d.update(cmd=torch.stack(cmd,1),mm=torch.stack(positions,1),stage_path=torch.stack(phases,1),
            motion=torch.stack(motion,1))
        if end==END:
            d.update(stop=discs(self,self.arena.data.qpos),velocity=discs(self,self.arena.data.qvel))
            res=self.result()
            d.update(**{k:res[k].clone() for k in ("points","regular","score","risk","health")},
                final=discs(self,self.arena.settled_q),settled=wp.to_torch(self.arena.stats)[:,2].clone(),
                speed=wp.to_torch(self.arena.last_speed).clone())
        return d,mark

@torch.no_grad()
def run(tag):
    seed,dr,n=SETS[tag]
    p=OUT/tag
    p.mkdir(exist_ok=True)
    if (p/"data.npz").exists():raise FileExistsError(tag)
    pairs=[("read",r) for r in list(base.RIVALS)+["br2"]*4]
    count=len(pairs)*2*n
    arg=Namespace(name=tag,seed=seed,layouts=n,dr=dr)
    meta=base.config(arg,pairs)
    meta.update(plan=digest(LOCK),roles=ROSTER)
    save(p/"design.json",meta)
    a,b=order(seed,count)
    g=Reserve(count,shared_localization=True)
    g.forest=load()
    t0=time.monotonic()
    def log(*x):print(tag,*x,round(time.monotonic()-t0,2),flush=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(arg,pairs,external=True)
        base.check_model(g.arena.model)
        g.before(n)
        g.offer=torch.zeros_like(g.idx)
        for t in range(A):
            g.tick(t)
            if t in (239,469,679):log("prefix",t)
        assert not g.released.any()
        common=dict(dr=wp.to_torch(g.arena.dr_params).clone(),side=g.side,role=g.idx//(2*n),board=seed+g.idx//2%n,start=qmm(g),
                 color=wp.to_torch(g.arena._colors).clone(),value=wp.to_torch(g.arena._values).clone())
        first,entry=g.part(A,B)
        snap=g.snapshot()
        common.update(tape=g.tape.clone(),delta=g.gain,**{"first_"+k:v for k,v in first.items()})
        log("entry",int((g.offer>0).sum()))
        marks=[];roots=[];leaves=[]
        for r in range(3):
            g.rewind(B,snap)
            d,signature=g.part(B,C,a[r])
            if not r:marks.append(signature)
            else:assert marks[0]==signature
            offer=g.branch.clone()
            roots.append(dict(**d,index=offer))
            inner=g.snapshot()
            for j in range(len(b[r])):
                g.rewind(C,inner)
                d,subsig=g.part(C,END,b[r][j])
                if j==0:marks.append(subsig)
                else:assert marks[-1]==subsig
                assert not ((g.branch==3)&(offer!=0)).any()
                index=torch.where(g.branch==3,9,offer*3+g.branch)
                leaves.append(dict(**d,index=index))
                log("leaf",r,j,int((d["points"]>=0).sum()))
            del inner
        data={k:v.cpu().numpy() for k,v in common.items()}
        for rows,pre in [(roots,"mid_"),(leaves,"")]:
            def stack(k):return torch.stack([z[k] for z in rows],1)
            rank=stack("index").argsort(1)
            for k in rows[0]:data[pre+k]=stack(k)[g.idx[:,None],rank].cpu().numpy()
    assert (data["index"]==np.arange(10)).all()
    assert (data["mid_index"]==np.arange(3)).all()
    assert (data["mid_cmd"][:,:,0]==data["mid_cmd"][:,:1,0]).all()
    np.savez_compressed(p/"data.npz",**data,allocation=a,sub=np.concatenate(b))
    meta.update(sha=digest(p/"data.npz"),signatures=[entry]+marks,seconds=time.monotonic()-t0)
    save(p/"manifest.json",meta)
    log("done")
if __name__=="__main__":
    assert read(LOCK)==protocol()
    run(sys.argv[1])
