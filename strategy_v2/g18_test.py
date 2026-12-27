"""CPU only. Historical on-policy fixtures. No G18 test results are used or written here."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np
from pathlib import Path
from strategy_v2.g18_run import register,OUT,N,KEEP,check
from strategy_v2.g18_live import Adviser
from strategy_v2.g18_data import outcomes,join
from strategy_v2.g18_eval import causal,replay,stats,csv_bytes


def test_batch(tag):
    # Recreate the precise 4-role order while keeping original positions for each observed trajectory.
    ids=np.arange(1536).reshape(8,192)[[2,4,1,3]].reshape(-1)
    source=OUT.parent/"stable294_gold"
    keys=("board","side","role","colors","values","q0","params","delay","sensors","cmd","skill","local","tracks","state",
          "active","score","winner","valid","health","foul_counts","gold_time","skill_usage","settled_q","gold_mask","route","estimate")
    a,b={},{}
    for branch,d in (("ppo",a),("vision",b)):
        with np.load(source/(tag+"_"+branch+".npz"),allow_pickle=False) as f:
            for k in keys:
                d[k]=f[k][ids]
            d["qpos"]=f["qpos"][ids,:26]
            d["role"]=np.arange(N)//192
    m=Adviser(N)
    score=np.zeros((N,2),np.float32)
    prev=np.zeros(N,bool)
    for j,t in enumerate((20,24)):
        h=slice(j*4,j*4+6)
        use,skill,val=m.advise(t,b["local"][:,h],b["tracks"][:,h],b["cmd"][:,t-5:t,0],
                             b["side"],b["state"][:,j],b["active"][:,t],prev)
        prev|=use
        score[:,j]=val
    check(np.array_equal(m.offered,b["route"]),"G11 first-offer membership")
    for k in b:
        b[k][~prev]=a[k][~prev]
    b.update(offered=m.offered,response=m.response,expected=m.expected,fast=m.fast,estimate=score)
    causal(a,b)
    check(not replay(a,a)[0].any() and not replay(b,b)[0].any(),"Repeat fixture")
    for index in (0,20,24):
        for i in np.flatnonzero(b["route"]==index)[:4]:
            one=Adviser()
            got=0
            for j,t in enumerate((20,24)):
                h=slice(4*j,4*j+6)
                result=one.query(t,a["local"][i,h],a["tracks"][i,h],a["cmd"][i,t-5:t,0],a["side"][i],a["state"][i,j])
                if result["skill"] is not None:
                    got=t
                if result["next_tick"] is None:
                    break
            check(got==index and int(one.offered[0])==b["offered"][i],"Single vehicle disagreement")
    row=outcomes(a,b,a["side"],np.maximum(b["route"],20),0)
    row.update({k:b[k] for k in ("side","board","role","route","offered","response","expected","fast")})
    row.update(noise=np.full(N,int(tag=="noise")),drift=np.zeros((N,2),bool),valid=np.ones((N,2),bool),
        time=np.column_stack((a["gold_time"],b["gold_time"])),winner=np.column_stack((a["winner"],b["winner"])))
    check((row["outcome"][~prev]==0).all(),"No-op fixture")
    return row


def test():
    register()
    d=join([test_batch(tag) for tag in ("fixed","noise")])
    q=stats(d)
    check(q["total"]==1536 and len(csv_bytes(d).splitlines())==1537,"Fixture balance")
    check(q["groups"]["all"]["wins"]["net"]==int(d["outcome"][:,0].sum()),"All-arm count")
    print("Historical shape and causal checks passed. No new win-rate evidence.")
    return d,q


if __name__=="__main__":
    test()
