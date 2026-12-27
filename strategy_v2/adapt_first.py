"""Fresh test at the earliest action-eligible instant. Actual read initiation, no future selection."""
from pathlib import Path
from time import monotonic
from argparse import Namespace
import numpy as np
import torch
import warp as wp
from strategy_v2.adapt_collect import Collector,OUT
from strategy_v2.adapt_arena import fetch,config,digest,save,PLAN,ROOT,RIVALS,check
from strategy_v2.adapt_net import load,load_model,PREV
from strategy_v2.mind_features import ACTIONS
from strategy_v2.mind_net import labels
from strategy_v2.adapt_joint import reconcile

DST=OUT/"first"
T=134
CONFIG={"standard":(16900000,False),"dr":(16910000,True)}
N=48

class First(Collector):
    def control(self,t,car,k,sums):
        out=super().control(t,car,k,sums)
        if t==T:
            self.first_stage=self.state[self.player,0].clone()
        return out

def spec():
    check()
    for key,h in fetch(PLAN)["files"].items():assert digest(ROOT/key)==h,key
    return dict(locked=digest(PLAN),source=digest(Path(__file__)),projection=digest(ROOT/"adapt_joint.py"),
         worlds_per_arm=2*len(RIVALS)*N,boards_per_domain=N,settings=CONFIG,prefix=T,
         actions=[*ACTIONS,"repeat_base","read"],primary="At t=20.1s, for actual read starts in stage 1 or 3, compare 3s leave (or return) versus suppressing new tactics. Use regular read outcomes, not the forced branch. Paired board bootstrap, split domains. No win inference.",
         secondary="Direction accuracy, paired event probability errors and control differences. Projection is diagnostic only.")


@torch.no_grad()
def run(tag):
    seed,dr=CONFIG[tag]
    n=2*N*len(RIVALS)
    dest=DST/(tag+".pt")
    if dest.exists():raise FileExistsError(dest)
    args=Namespace(name=tag,seed=seed,layouts=N,dr=dr)
    pairs=[("read",r) for r in RIVALS]
    meta=config(args,pairs)
    g=First(n,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        g.tape=torch.zeros((n,T//2,32),device=g.device)
        g.fork=False
        for j in range(T):g.tick(j)
        assert not g.state[g.player,10].any()
        g.fork=True
        snapshot=g.snapshot()
        initial=g.telemetry()
        out=[]
        for a in (0,1,2,3,4,5,0,-1):
            g.rewind(T,snapshot)
            hist,y,valid=g.branch(T,a)
            if not out:ref=hist
            else:assert torch.equal(hist,ref)
            out.append((y,valid,g.first_stage))
        d=dict(initial=initial,history=ref,outcome=torch.stack([row[0] for row in out],1),
               valid=torch.stack([row[1] for row in out],1),stage=torch.stack([row[2] for row in out],1),
               board=g.idx//2%N+seed,tape=torch.cat([g.tape,ref[:,-1:]],1))
        assert torch.equal(d["tape"][:,-8:],ref)
        torch.save({k:v.cpu() for k,v in d.items()},dest)
        meta.update(hash=digest(dest),protocol=digest(DST/"plan.json"))
        save(DST/(tag+".json"),meta)
        print(tag,torch.bincount(d["stage"][:,-1].long()).tolist(),flush=True)


@torch.no_grad()
def summarize():
    torch.set_num_threads(2)
    rng=np.random.default_rng(88103)
    new=load()
    old=load_model(PREV/"model")
    pieces=[]
    for name,(seed,dr) in CONFIG.items():
        file=DST/(name+".pt")
        meta=fetch(DST/(name+".json"))
        assert meta["hash"]==digest(file) and meta["protocol"]==digest(DST/"plan.json")
        assert np.array_equal(np.repeat(np.tile(np.arange(N)+seed,len(RIVALS)),2),torch.load(file,weights_only=True,map_location="cpu")["board"])
        data=torch.load(file,weights_only=True,map_location="cuda")
        y,ok=labels(data)
        p=old(data["history"])[0]
        _,q0=new.batch(data["tape"],torch.tensor([T//2],device="cuda"))
        q=new.blend(q0[:,0],p)
        pieces.append([v.cpu().numpy() for v in (data["board"],data["stage"],y,ok,q,p,data["outcome"])])
    board,stage,y,ok,q,p,raw=[np.concatenate(col) for col in zip(*pieces)]
    result=dict(n=len(ok),valid=int(ok.sum()),plan=digest(DST/"plan.json"),arms={})
    def groups(a,b,mask):
        dif=(a-b)*mask
        totals=0
        for seed,_ in CONFIG.values():
            blocks=np.array([[dif[board==seed+i].sum(),mask[board==seed+i].sum()] for i in range(N)])
            totals=totals+blocks[rng.integers(N,size=(16384,N))].sum(1)
        return dict(net=float(dif.sum()),delta=float(dif.sum()/mask.sum()),
                 ci=np.percentile(totals[:,0]/np.maximum(totals[:,1],1),[2.5,97.5]).tolist())
    z=y[:,:,1,:5].argmax(-1)
    for k,j,s,e,kind in ((2,0,1,12,"draw"),(3,1,3,11,"recall")):
        mask=ok&(stage[:,-1]==s)
        if not mask.any():
            result["arms"][kind]=dict(n=0)
            continue
        u=y[:,0,1,e]
        v=y[:,-1,1,e]
        goal=v*(1-u)
        lost=u*(1-v)
        joint=reconcile(q[:,0,1,6+j],q[:,k,1,6+j],q[:,k,1,8+j],q[:,k,1,10+j])
        rawscore=((goal-q[:,k,1,8+j])**2+(lost-q[:,k,1,10+j])**2)*.5
        newscore=((goal-joint[:,1])**2+(lost-joint[:,2])**2)*.5
        margin=(raw[:,:,-1,2]-raw[:,:,-1,3])
        result["arms"][kind]=dict(n=int(mask.sum()),positive=int(goal[mask].sum()),negative=int(lost[mask].sum()),
             both=int((u*v)[mask].sum()),triggered=groups(v,u,mask),
             repeated_only=int((y[:,6,1,e]*(1-u))[mask].sum()),
             base_repeat_changes=int((z[mask,6]!=z[mask,0]).sum()),action_changes=int((z[mask,-1]!=z[mask,0]).sum()),
             read_vs_forced_changed=int((z[mask,k]!=z[mask,-1]).sum()),
             mean_4_8s_margin_difference=groups(margin[:,-1],margin[:,0],mask),
             raw_pair_brier=float(rawscore[mask].mean()),joint_pair_brier=float(newscore[mask].mean()),
             brier_diff=groups(newscore,rawscore,mask),predicted_plus=float(joint[mask,1].sum()),
             predicted_minus=float(joint[mask,2].sum()))
    newhit=(q[:,0,1,:5].argmax(-1)==z[:,0]).astype(float)
    oldhit=(p[:,0,1,:5].argmax(-1)==z[:,0]).astype(float)
    result["base_accuracy"]=dict(new=float(newhit[ok].mean()),old=float(oldhit[ok].mean()),effect=groups(newhit,oldhit,ok))
    save(DST/"audit.json",result)
    print(result)

if __name__=="__main__":
    DST.mkdir(parents=True,exist_ok=True)
    path=DST/"plan.json"
    if not path.exists():save(path,spec())
    import json
    assert fetch(path)==json.loads(json.dumps(spec()))
    for name in CONFIG:
        if not (DST/(name+".pt")).exists():run(name)
    summarize()
