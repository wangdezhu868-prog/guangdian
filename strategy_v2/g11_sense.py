"""Independently verify G10 diagnostics, rival contact and conditional side on the new G11 PPO trajectories."""
from pathlib import Path
import numpy as np
from strategy_v2.g11_design import OUT,ROOT,SEEDS,digest,read,save,checked,N,RECORD,ARMS
from strategy_v2.g11_audit import audit
from strategy_v2.g10_inputs import TIMES,BENCH,pads,BINARY
from strategy_v2.g10_data import features,plate_bits
from strategy_v2.g10_window import windows
from strategy_v2.g10_lane import lane
from strategy_v2.g10_report import model,batched,paired_gain,scores,multi

G10=ROOT/"results"/"g10"
I=[TIMES.index(t) for t in BENCH]


def reference(z,i,s,t,branch=0):
    """Replay identity-based truth. Stops before any inactive snapshot."""
    a=t-RECORD
    hit=z["contact"][branch,i]
    own=z["colors"][i]==s+1
    xy=z["qpos"][branch,i,:,4:].reshape(len(hit),32,3)
    delta=(xy[a,:,0]-xy[a-4,:,0])*(2*s-1)*1000.
    contact=hit[a,s]&own
    held=contact&hit[a-4,s]
    progress=held&(delta>=60.)
    continuous=progress&hit[a-4:a+1,s].all(0)
    event=0
    for j in range(1,5):
        if not z["active"][branch,i,a+j]:
            event=4
            break
        new=hit[a+j,1-s]&~own&~hit[a,1-s]
        if new.any():
            values=xy[a+j,new,1]
            event=int((values<1.).any())+2*int((values>=1.).any())
            break
    return [contact.any(),progress.any(),held.any() and not progress.any(),continuous.any()],event


def evaluate(tag):
    z,keep=audit(tag)
    side=np.arange(N)%2
    x,force=features(z,side)
    bits=pads(plate_bits(force)[:,1:1+len(TIMES)],side)
    live=z["active"][0][:,np.array(BENCH)-RECORD]&keep[:,None]
    target=np.zeros((N,len(I),4),bool)
    event=np.full(live.shape,-1)
    for row,j in zip(*np.nonzero(live)):
        target[row,j],event[row,j]=reference(z,row,int(side[row]),BENCH[j])
    out=dict(board=z["board"],domain=np.full(N,int(tag=="random")),live=live,target=target,event=event,
            seen=x[:,I,11]>.5,ey=x[:,I,20]+x[:,I,21],vy=x[:,I,22],won=z["winner"][0]==side,
            forced=z["winner"][2]==side,late=z["winner"][3]==side)
    for mode,h in (("vision",x),("fused",np.concatenate([x,bits],-1))):
        w=windows(h)[:,np.array(I)-4]
        pred=batched(w.reshape(-1,w.shape[-1]),model("window_"+mode))
        out[mode]=pred.reshape(N,len(I),-1)[:,:,[0,1,2,4]]
    v=np.stack([lane(x[:,j-4:j+1],z["tracks"][0,:,t-RECORD],side) for t,j in zip(BENCH,I)],1)
    q=v.reshape(-1,v.shape[-1])
    out["side_p"]=batched(q,model("lane"))[:,1].reshape(N,len(I))
    out["dist"]=batched(q,model("event")).reshape(N,len(I),5)
    return out


def summarize(d,subset):
    ok=d["live"]&subset
    a,b=np.nonzero(ok)
    block=d["domain"][a]
    board=d["board"][a]
    cuts=read(G10/"window.json")["limits"]
    result={}
    for j,col in enumerate((0,1,2,4)):
        name=BINARY[col]
        y=d["target"][a,b,j]
        item=result[name]={}
        for mode in ("vision","fused"):
            p=d[mode][a,b,j]
            item[mode]=scores(y,p,cuts[mode][name])
        delta=(d["fused"][a,b,j]-y)**2-(d["vision"][a,b,j]-y)**2
        item["delta_brier"]=paired_gain(delta,board,block)
    event=d["event"][a,b]
    p=d["dist"][a,b]
    result["event"]=dict(pooled=multi(event,p),new=scores((event>0)&(event<4),p[:,1:4].sum(1),.5))
    base=d["ey"][a,b]
    seen=d["seen"][a,b]
    true=(event==2)
    side=d["side_p"][a,b]
    single=(event==1)|(event==2)
    for name,z in (("all",single),("seen",single&seen),("central",single&seen&(abs(base)<=150.)),("missing",single&~seen)):
        if not z.any():
            continue
        good=((side[z]>=.5)==true[z]).astype(float)
        item=result["side_"+name]=dict(n=int(z.sum()),correct=int(good.sum()),accuracy=float(good.mean()),metrics=scores(true[z],side[z]))
        if name in ("seen","central"):
            for dt in (0.,.3,.6):
                projected=base[z]+dt*d["vy"][a,b][z]
                match=((projected>=0)==true[z]).astype(float)
                item[str(dt)]=dict(accuracy=float(match.mean()),paired=paired_gain(good-match,board[z],block[z]))
    return result


def main():
    rec=[evaluate(k) for k in SEEDS]
    d={k:np.concatenate([v[k] for v in rec]) for k in rec[0]}
    proof=dict(source=digest(Path(__file__)),trial=digest(OUT/"report.json"),
               g10_window=digest(G10/"window.json"),g10_lane=digest(G10/"lane.json"))
    pred=OUT/"sensors.npz"
    if not pred.exists():
        np.savez_compressed(pred,**d)
    with np.load(pred,allow_pickle=False) as f:
        for k,v in d.items():
            checked(np.allclose(v,f[k],atol=2.e-6),"Observation drift")
    with np.load(OUT/"predictions.npz") as z:
        checked(np.allclose(z["contact"][:,:,[0,1,2,4]],d["fused"][:,:2]),"Wrong pre-action state")
        checked(np.allclose(z["last_features"][:,:,:5],d["dist"][:,:2]),"Inconsistent side model")
        checked(np.allclose(z["last_features"][:,:,5],d["side_p"][:,:2]),"Inconsistent conditional head")
    proof["predictions"]=digest(pred)
    rows=dict(all=summarize(d,True),standard=summarize(d,d["domain"][:,None]==0),random=summarize(d,d["domain"][:,None]==1))
    time={str(t):summarize(d,(np.arange(len(I))==j)[None]) for j,t in enumerate(BENCH)}
    save(OUT/"sensors.json",dict(proof=proof,rows=rows,time=time))
    print("all",rows["all"]["side_all"])
    print("seen",rows["all"]["side_seen"])
    print("center",rows["all"]["side_central"])
    print("slow",time["28"]["same_but_slow"])


if __name__=="__main__":
    main()
