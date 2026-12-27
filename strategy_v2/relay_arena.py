"""Fork the 102 s and 105 s decision states, retain pre-choice evidence and full board playback."""
import sys,time
from argparse import Namespace
import torch,warp as wp
import numpy as np
from strategy_v2.relay_protocol import base,OUT,LOCK,ARMS,ROSTER,SETS,plan,digest,read,save,ROOT,PRIOR
from strategy_v2.pulse_forest import predict,load
from strategy_v2.watch_alt import gate
from strategy_v2.end_actions import intervene
from strategy_v2.watch_rule import row
A=680
B=700
END=800
DESIGN=OUT/"arena.json"
def design():
    assert read(LOCK)==plan()
    return dict(parent=digest(LOCK),code=digest(ROOT/"relay_arena.py"),
           checkpoints=[A,B],arms=ARMS,labels=["board state mm at 102 and after every fourth tick","motion before second choice and 6 seconds after","monitor"],
           replicate="0/3 branch at 105, all 3 second alternatives share the same first 3 s. Permute 1 vs 2 first actions per world, then all children. Read evaluated between active branches.",
           entry="Only for fresh guard at 102. Continue first action if 105 second measurement stale. No second override after read. Probe and direct use same existing feedback, from first release apply seven-velocity safety heuristic.")
def qmm(g):
    q=wp.to_torch(g.arena.data.qpos)
    xy=torch.cat((q[:,:4],q[:,4:].reshape(g.n,-1,3)[:,:,:2].flatten(1)),1)
    return (xy*1000.).round().short()

class Relay(base.Run):
    def control(self,t,car,k,sums):
        i=self.player
        if t==A:
            self.tape[:,-1]=row(torch,self.hist,self.ctx[i])
            # The only consumer of model inputs here. Choices are stored before the override.
            pred=predict(self.tape.cpu().numpy(),self.forest)[:,:2]
            v=torch.as_tensor(pred,device=self.device)
            ready=(self.state[i,0]==8)&base.fresh(k[i])
            old=ready&((self.now[i,2]-self.now[i,3])<-.14)
            add=ready&~old&(v[:,1]>0.)&(v[:,1]>v[:,0])
            self.choice=dict(delta=v,gate=old,opens=add,control=old.long()+2*add.long())
        if A<=t<=B and (t-A)%2==0:
            self.frames.append(row(torch,self.hist,self.ctx[i]))
        if t!=B:return super().control(t,car,k,sums)
        self.signature=base.fingerprint([self.hist,car,k,sums,self.state,self.h,self.now,self.future,
                self.prev_cmd,self.released.int(),wp.to_torch(self.arena.data.qpos),wp.to_torch(self.arena.data.qvel)]
                +[h for _,_,h in self.nets])
        ok=base.fresh(k[i])
        move=torch.where(self.released&ok,self.child,0)
        full=torch.zeros_like(self.code)
        full[i]=move.int()
        self.second=dict(actual=move,current=self.state[i].clone(),track=ok,at3=self.telemetry(),frame=self.frames.pop())
        a,b,j=intervene(torch,1,full,self.code,t*.15,self.ctx,self.now,self.future,car,k,sums,self.teams,self.state)
        self.second["requested"]=j[i].clone()
        return a,b
    def run_part(self,start,end):
        log=[];st=[];cmd=[];path=[];pos=[];changed=[]
        for t in range(start,end):
            self.tick(t)
            if t==start:
                mark=(self.mark if t==A else self.signature)+":"+base.fingerprint([self.rivals_cmd()])
            if t+1-start in (8,20,40,60,end-start):path.append(self.telemetry())
            if t-start<40:cmd.append(self.rivals_cmd())
            if (t+1-start)%4==0:pos.append(qmm(self))
            log.append(self.trace)
            changed.append(self.vchange)
            st.append(self.state[self.player,0].byte())
        return dict(local=torch.stack(log,1),seq=torch.stack(st,1),adjust=torch.stack(changed,1),
               cmd=torch.stack(cmd,1),path=torch.stack(path,1),board_mm=torch.stack(pos,1)),mark

def assignments(seed,count):
    perm=base.order(seed,count,2)
    first=np.stack([perm[0]+1,np.zeros(count,int),perm[1]+1])
    sub=[base.order(seed+81+r,count,2 if r==1 else 3) for r in range(3)]
    return first,sub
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
    meta.update(plan=digest(DESIGN),roles=ROSTER,arms=ARMS)
    save(p/"design.json",meta)
    a,b=assignments(seed,count)
    g=Relay(count,shared_localization=True)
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
            if t in (219,449,679):log("prefix",t)
        assert not g.released.any()
        snap=g.snapshot()
        table=torch.tensor([[0,3,3],[1,4,5],[2,6,7]],device=g.device)
        common=dict(side=g.side,role=g.idx//(2*n),board=seed+g.idx//2%n,start=qmm(g),
                 color=wp.to_torch(g.arena._colors).clone(),value=wp.to_torch(g.arena._values).clone())
        marks=[];roots=[];leaves=[]
        for r in range(3):
            g.rewind(A,snap)
            g.offer=torch.as_tensor(a[r],device=g.device)
            g.frames=[]
            d,signature=g.run_part(A,B)
            if r==0:
                common.update(x=g.tape.clone(),**g.choice)
                marks.append(signature)
            else:
                assert marks[0]==signature
                assert all(torch.equal(v,common[k]) for k,v in g.choice.items())
            assert len(g.frames)==10
            roots.append(dict(**d,**g.entry,frames=torch.stack(g.frames,1),offer=g.offer))
            inner=g.snapshot()
            for j in range(len(b[r])):
                g.rewind(B,inner)
                g.child=torch.as_tensor(b[r][j],device=g.device)
                d,subsig=g.run_part(B,END)
                if j==0:marks.append(subsig)
                else:assert marks[-1]==subsig
                assert len(g.frames)==10
                res=g.result()
                leaves.append(dict(**d,**g.second,index=table[g.offer,g.child],arm=g.offer,child=g.child,
                    **{k:res[k].clone() for k in ("points","regular","score","risk","health")}))
                log("leaf",r,j,int((res["points"]>=0).sum()))
            del inner
        data={k:v.cpu().numpy() for k,v in common.items()}
        for rows,key,pre in [(roots,"offer","first_"),(leaves,"index","")]:
            def stack(k):return torch.stack([z[k] for z in rows],1)
            rank=stack(key).argsort(1)
            for k in rows[0]:data[pre+k]=stack(k)[g.idx[:,None],rank].cpu().numpy()
    assert (data["index"]==np.arange(8)).all()
    assert (data["first_offer"]==np.arange(3)).all()
    assert (data["first_cmd"][:,:,0]==data["first_cmd"][:,:1,0]).all()
    assert np.array_equal(gate(data["x"],data["first_stage"][:,0]),data["gate"])
    np.savez_compressed(p/"data.npz",**data,allocation=a,sub=np.concatenate(b))
    meta.update(sha=digest(p/"data.npz"),signatures=marks,seconds=time.monotonic()-t0)
    save(p/"manifest.json",meta)
    log("done")
if __name__=="__main__":
    tag=sys.argv[1]
    if tag=="freeze":
        if DESIGN.exists():raise FileExistsError()
        save(DESIGN,design())
    else:
        assert read(DESIGN)==design()
        run(tag)
