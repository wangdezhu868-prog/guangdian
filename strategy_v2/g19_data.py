"""CPU proof of common histories and paired trajectory archive. No hidden labels feed planners."""
import sys
from pathlib import Path
import numpy as np
from strategy_v2.g19_run import (ROOT,G18,OUT,OLD,TAGS,TIMES,LOCK,KEEP,ARMS,check,sha,put,read,
            request,rows,load,archive,lock,join)
from strategy_v2.stable294_gold_eval import scored
from strategy_v2.g18_live import Adviser
from strategy_v2.g19_gpu import motion
from strategy_v2.g7_options import allowed

def eq(a,b,why):
    if not np.array_equal(a,b):raise ValueError(why)
def verify(d,tag,key,train=True):
    layout=rows(tag,train)
    meta=read(archive(tag,key,train).with_suffix(".json"))
    check((meta["key"],meta["tag"],meta["train"],meta["valid"],meta["n"],meta["peaks"])==
        (key,tag,train,len(d["side"]),len(d["side"]),d["peaks"].tolist()),"wrong archive")
    for k,v in layout.items():eq(d[k],v,k)
    n=len(d["side"]);i=np.arange(n)
    side=d["side"];cmd=d["cmd"];active=d["active"]
    for k in ("q0","qpos","cmd","velocity","obs","native","state","tracks","settled_q","gold_time"):
        check(np.isfinite(d[k]).all(),"nonfinite "+k)
    check(d["valid"].all() and not d["health"].any(),"health")
    check(n*192>d["peaks"][0] and 768>d["peaks"][1] and not (int(d["peaks"][2])&~1536),"capacity")
    eq(d["sensors"],np.column_stack((side,1-side)),"sensor order")
    check((np.ptp(d["params"][:,0])>0)==(tag=="noise"),"drift")
    eq(d["qpos"][:,0],d["q0"],"initial")
    eq(d["obs"][:,:10],d["local"],"local packing")
    eq(d["alerts"][:,-1],d["foul_counts"],"alerts")
    check(not d["alerts"][:,0].any() and (np.diff(d["alerts"],axis=1)>=0).all(),"warning history")
    t=d["gold_time"]
    eq(active,((t[:,None]>.15*np.arange(400)+.0005)|(t[:,None]==0.)),"clock")
    pts=scored(d["settled_q"][:,4:].reshape(n,32,3),d["colors"],d["values"])
    mask=(pts[:,0]>0)+2*(pts[:,1]>0)
    eq(d["score"],pts,"score")
    eq(d["gold_mask"],mask,"mask")
    eq(d["winner"],np.where((mask==1)|(mask==2),mask-1,-1),"outcome")
    eq(mask>0,t>0,"end time")
    for lo in range(0,n,32):
        sl=slice(lo,lo+32)
        s=d["qpos"][sl,:,4:].reshape(-1,400,32,3)
        goals=scored(s,d["colors"][sl,None],d["values"][sl,None]).any(2)
        check(not (active[sl]&goals).any(),"past earlier goal")
    if key=="ppo":
        check(not d["route"].any() and not d["request"].any(),"ppo modified")
    else:
        m=Adviser(n)
        for j,t in enumerate((20,24)):
            sl=slice(t-20,t-14)
            use,skill,_=m.advise(t,d["local"][:,sl],d["tracks"][:,sl],cmd[:,t-5:t,0],side,
                           d["state"][:,j],active[:,t],m.taken>0)
            eq(use,d["route"]==t,"route")
            eq(d["skill"][use,t,0],skill[use],"skill")
        for k in ("offered","expected","response"):eq(d[k],getattr(m,k),k)
    if train:
        eq(d["request"],request(tag,key,layout),"request")
        check((d["route"]==20).all(),"first change")
    for j,t in enumerate(TIMES):
        x=d["obs"][:,t-15];act=d["request"][:,j]
        ok=(d["route"]==20)&active[:,t]&(x[:,11]>.5)&(x[:,23]<.45)&((act!=2)|allowed(x))
        eq(d["action"][:,j],np.where(ok,act,0),"availability")
        for k in range(4):
            a=d["obs"][:,t+k-15] if t+k<=32 else None
            native=d["native"][:,j,k];after=cmd[:,t+k,0]
            same=(np.linalg.norm(native,axis=1)<=.3801)|(d["action"][:,j]==0)
            eq(native[same&active[:,t+k]],after[same&active[:,t+k]],"native override")
            changed=(after!=native).any(1)&active[:,t+k]
            brake=changed&(d["action"][:,j]==1)
            evade=changed&(d["action"][:,j]==2)
            check((~changed|brake|evade).all(),"unknown action")
            check(np.allclose(np.linalg.norm(after[brake],axis=1),.325,atol=.00001),"brake speed")
            check((after[evade,0]==0).all() and (np.abs(after[evade,1])<.3801).all() and
                  (after[evade,1]*x[evade,24]>0).all() and (k<2 or not evade.any()),"side step")
            if a is not None:
                car=np.column_stack((a[:,0],a[:,20]+1000.))
                kin=np.column_stack((np.where(a[:,11]>.5,0.,-1.),a[:,21]+car[:,1],a[:,:2],a[:,23]))
                est=motion(d["action"][:,j],k,native,active[:,t+k],car,kin,x)
                check(np.allclose(after[active[:,t+k]],est[active[:,t+k]],atol=.00001),"local motion")
def prefix(a,b,t,mask=None):
    use=slice(None) if mask is None else mask
    for k in ("board","side","role","q0","delay","params","sensors","colors","values"):
        eq(a[k][use],b[k][use],"reset "+k)
    ends=dict(cmd=t,skill=t,qpos=t+1,velocity=t+1,alerts=t+1,active=t+1,obs=t-14,
              tracks=t-14,state=1 if t==20 else 2)
    for k,end in ends.items():eq(a[k][use,:end],b[k][use,:end],"prefix "+k+" at "+str(t))
    eq(a["cmd"][use,t,1],b["cmd"][use,t,1],"non-simultaneous")
def replay(a,b,mask,strict=True):
    keys=["active","obs","skill","cmd","qpos","velocity","alerts","local","tracks","state","native",
          "winner","score","health","valid","gold_time","foul_counts","settled_q","gold_mask","skill_usage"]
    if strict:keys+=["route","expected","response","offered","estimate","action"]
    for k in keys:eq(a[k][mask],b[k][mask],"replay "+k)
def inputs(d,t):
    return np.concatenate((d["obs"][:,t-20:t-14],np.pad(d["cmd"][:,t-5:t,0],((0,0),(0,1),(0,0)))),2)
def targets(d,t):
    # Future directions 0.6 and 1.2 s. A new decision at t+8 is simultaneous with its rival.
    side=d["side"];h=np.array([t+4,t+8]);v=d["cmd"][:,h,1]
    x=v[:,:,0]*(1-2*side[:,None]);y=v[:,:,1]
    return np.where(~d["active"][:,h],5,np.where(x*x+y*y<.01,0,np.where(np.abs(x)>=np.abs(y),
           np.where(x<0,1,2),np.where(y<0,3,4)))).astype("i1")
def make(tag):
    rep=load(tag,"again")
    verify(rep,tag,"again")
    original=load(tag,"00")
    check(not any(read(archive(tag,"00").with_suffix(".json"))["old"].values()),"old trace mismatch")
    for j,folder in enumerate((G18,OLD)):
        use=original["src"]==j
        with np.load(folder/(tag+"_g18.npz")) as z:
            for k in ("q0","score","gold_time","settled_q","skill","skill_usage","local","tracks","state","sensors",
                      "route","offered","cmd","response","expected","foul_counts","winner","qpos","active","side"):
                eq(z[k][original["idx"][use]],original[k][use],"old replay "+k)
    n=len(rep["side"]);idx=np.arange(n)
    data=rows(tag,True)
    first=[];late=[];refs=[];records=[];total=0
    for key in ARMS[:-1]:
        d=load(tag,key)
        verify(d,tag,key)
        prefix(original,d,24)
        i,j=map(int,key)
        if not j:
            base=d
            first.append(targets(d,24))
            late.append(inputs(d,32))
            refs.append(d["active"][:,32])
        prefix(base,d,32)
        repeat=(rep["request"]==d["request"]).all(1)
        replay(rep,d,repeat)
        total+=int(repeat.sum())
        actual=d["action"]
        no=(actual==0).all(1)
        replay(original,d,no,strict=False)
        side=d["side"]
        change=np.stack([((d["native"][:,j]!=d["cmd"][:,t:t+4,0]).any(2)&d["active"][:,t:t+4]).sum(1) for j,t in enumerate(TIMES)],1)
        rec=dict(win=(d["winner"]==side),tie=d["winner"]<0,risk=(d["foul_counts"][idx,side]>0).any(1),
             foul=d["foul_counts"][idx,side],gold_time=d["gold_time"],act=actual,executed=change,
             response=targets(d,32),skill=d["skill"][:,20:41],cmd=d["cmd"][:,20:41],pose=d["qpos"][:,20:41,:4])
        records.append(rec)
        print(tag,key,"verified",int(repeat.sum()),flush=True)
    check(total==n,"proof incomplete")
    data.update(x=inputs(original,24),future=np.stack(late,1),head=np.stack(first,1),
        live=original["active"][:,24],late=np.stack(refs,1),noise=np.full(n,int(tag=="noise")))
    for k in records[0]:data[k]=np.stack([item[k] for item in records],1)
    return data
def main():
    setup=lock()
    data=join([make(tag) for tag in TAGS])
    p=OUT/"paired.npz"
    if p.exists():
        with np.load(p) as f:
            for k,v in data.items():eq(f[k],v,k)
    else:np.savez_compressed(p,**data)
    meta=dict(setup=setup,code=sha(Path(__file__)),paired=sha(p),boards=len(np.unique(data["board"])),n=len(data["side"]),
        raw={tag:{k:read(archive(tag,k).with_suffix(".json"))["raw"] for k in ARMS} for tag in TAGS})
    put(OUT/"paired.json",meta)
    print(meta["n"],meta["boards"],meta["paired"])
if __name__=="__main__":main()
