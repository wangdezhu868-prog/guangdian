"""Independent validation of actual first-time on-device branch selection."""
from pathlib import Path
import numpy as np
from strategy_v2.g8_design import ROOT,OUT,FORK,HISTORY,RECORD,END,SHAPE,N,SEEDS as FIRST,LAYOUTS,read,save,digest,checked
from strategy_v2.g8_confirm import protocol,CONF,SEEDS
from strategy_v2.g8_live import read_model,predict
from strategy_v2.g8_inputs import vision,decision
from strategy_v2.g8_score import compare_all
from strategy_v2.g8_data import FT,T,physical_labels


def audit(tag):
    file=CONF/(tag+".npz")
    info=read(file.with_suffix(".json"))
    checked(info["digest"]==digest(file) and info["protocol"]==protocol(),"Confirmation source mismatch")
    checked(info["tag"]==tag and info["seed"]==SEEDS[tag],"Seed mismatch")
    with np.load(file,allow_pickle=False) as f:
        d=dict(f)
    checked(not d["trackers"].any() and len(set(d["prefix"]))==1,"Sensor or checkpoint mismatch")
    checked(np.array_equal(d["board"].reshape(SHAPE),np.broadcast_to(SEEDS[tag]+np.arange(LAYOUTS)[None,:,None],SHAPE)),"Board IDs")
    for key in ("state","frames","gain","fast","ask","tracks"):
        checked((d[key]==d[key][:1]).all(),"Unequal "+key)
    for key in ("local","qpos","contact","active"):
        checked((d[key][:,:,:FT+1]==d[key][:1,:,:FT+1]).all(),"Unequal fork "+key)
    w,v,t=d["winner"],d["valid"].astype(bool),d["gold_time"]
    checked(v.shape==(3,N) and np.array_equal(v,d["health"]==0),"Health")
    touched=d["score"]>0
    first=np.where(touched.sum(-1)==1,touched.argmax(-1),-1)
    checked(np.array_equal(first[v],w[v]) and np.array_equal((t>0.)[v],touched.any(2)[v]),"Gold score mismatch")
    checked(((t>=0)&(t<=60.0001)).all(),"Time range")
    times=np.arange(RECORD,END+1)*.15
    live=d["active"]
    checked(np.array_equal(live[v],((t[:,:,None]==0.)|(t[:,:,None]>times+.0005))[v]),"Inactive request")
    idx=np.arange(N)
    side=idx%2
    seen=np.stack([vision(d["local"][0,:,k-RECORD],d["tracks"][0,:,j],side) for j,k in enumerate(HISTORY)],1)
    checked(np.array_equal(d["frames"][0],seen),"Camera features")
    x,ok,fast=decision(seen,d["state"][0])
    gate=read_model(OUT/"gate.npz")
    gain=predict(x,gate)[:,0]
    ask=ok[:,0]&(gain>float(gate["gate"]))&live[0,:,FT]
    checked(np.allclose(d["gain"][0],gain,atol=2.e-6) and np.array_equal(d["ask"][0],ask),"Live model mismatch")
    checked(np.array_equal(fast,d["fast"][0]) and np.array_equal(d["skills"][1,ask,FT,0],fast[ask]),"Action execution mismatch")
    cmd=d["cmd"]
    checked(cmd.shape==(3,N,T,2,2) and np.isfinite(cmd).all() and not cmd[~live].any(),"Commands")
    checked((cmd[:,:,:FT]==cmd[:1,:,:FT]).all() and (cmd[:,:,FT,1]==cmd[:1,:,FT,1]).all(),"Non-causal commands")
    checked((cmd[:,~ask,FT,0]==cmd[:1,~ask,FT,0]).all() and (cmd[2,:,FT,0]==cmd[0,:,FT,0]).all(),"Baseline first command")
    use=np.repeat(v.reshape(3,*SHAPE).all((0,-1)).reshape(-1),2)
    risk=(d["foul_counts"][:,idx,side]>0).any(-1)
    return dict(board=d["board"],side=side,domain=np.full(N,int(tag.endswith("_dr"))),opponent=idx//(2*LAYOUTS),
            win=(w==side[None]).T.astype(float),risk=risk.T.astype(float),pending=(w<0).T.astype(float),
            ask=ask,gain=gain,keep=use,first_cmd_changed=np.linalg.norm(cmd[1,:,FT,0]-cmd[0,:,FT,0],axis=-1)>.05)


def load():
    d=[audit(tag) for tag in SEEDS if (CONF/(tag+".json")).exists()]
    checked(len(d)>0,"No confirmation batch")
    return {k:np.concatenate([q[k] for q in d]) for k in d[0]}


def main():
    d=load()
    checked(not set(d["board"])&{s+i for s in FIRST.values() for i in range(LAYOUTS)},"Layout reuse")
    results=compare_all(d,d["ask"],1,2,d["gain"])
    results["first_cmd_change_50mmps"]=int((d["first_cmd_changed"]&d["keep"]).sum())
    results["batches"]={tag:read(CONF/(tag+".json")) for tag in SEEDS if (CONF/(tag+".json")).exists()}
    results["script"]=digest(Path(__file__))
    save(CONF/"report.json",results)
    return results


if __name__=="__main__":
    main()
