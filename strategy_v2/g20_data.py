"""Reconstruct labels from the exact camera permutation, selected route and accepted commits.
Pure NumPy. The optional unavailable identities are left unknown, never nearest-neighbour guesses.
"""
from strategy_v2.g20_run import *
from strategy_v2.g19_gpu import motion
from strategy_v2.g7_options import allowed
from strategy_v2.stable294_gold_eval import scored
from strategy_v2.stable294_capacity import check_peaks
from strategy_v2.g19_data import targets
import numpy as np
def same(a,b,k):
    if not np.array_equal(a,b):raise ValueError("drift "+k+" "+str(a.shape))
def visible_ids(d):
    # Reclaiming a slot changes its identity. An aged slot retains the last measured source.
    n=len(d["side"])
    seen=d["seen"];maps=d["map"]
    ids=np.full((n,2,32),-1,"i1")
    out=np.full((n,41,2,32),-1,"i1")
    nmeas=ambiguous=0
    for t in range(41):
        live=d["active"][:,t]
        age=maps[:,t,:,:,2]
        ids[age<0]=-1
        idx=np.where((age==0)&live[:,None,None])
        if len(idx[0]):
            pos=maps[:,t][idx][:,:2]
            det=seen[:,t][idx[:2]]
            rot=d["rot"][:,t][idx[:2]].astype(int)
            match=(det[:,:,0]==pos[:,None,0])&(det[:,:,1]==pos[:,None,1])
            check((match.sum(1)>0).all(),"lost exact camera link")
            unique=match.sum(1)==1
            lane=match.argmax(1)
            check(((rot>=0)&(rot<32)).all() and (rot[:,1]%2==1).all(),"rotation")
            ids[idx]=np.where(unique,(rot[:,0]+rot[:,1]*lane)%32,-2)
            nmeas+=len(lane);ambiguous+=int((~unique).sum())
        check(not ((ids==-1)&(age>=0)&live[:,None,None]).any(),"unknown old slot")
        out[:,t]=ids
    return out,nmeas,ambiguous

def anchor(d,source):
    # -1 no active piece route, -2 ambiguous detection, -3 match ended.
    n=len(d["side"]);ii=np.arange(n)
    target=np.full((n,41),-3,"i1");commit=np.full(n,-1,"i1")
    latest=np.full(n,-1,"i1");lc=d["slot"]
    update=np.diff(d["commits"],axis=1,prepend=0)
    check(np.isin(update,[0,1]).all(),"count")
    same(update==1,lc>=0,"commit markers")
    new=lc>=0
    check(not (new&~d["active"][:,:41]).any(),"late commit")
    same(d["skill"][:,:41,1][new],d["request_skill"][new],"chosen skill")
    scores=d["scores"][new]
    same(scores.argmax(-1),lc[new],"first maximum")
    same(scores.max(-1),d["maxscore"][new],"score")
    check((d["maxscore"][new]>-1.e7).all(),"infeasible")
    for t in range(41):
        live=d["active"][:,t]
        chosen=d["skill"][:,t,1]
        now=new[:,t]
        anchored=now&~np.isin(chosen,[-1,7,8])
        commit[now]=t
        latest[now]=-1
        slot=lc[:,t]%32
        linked=source[ii,t,1,slot]
        check((linked[anchored]!=-1).all(),"no anchor source")
        latest[anchored]=linked[anchored]
        if t:
            kept=live&~now&(chosen>=0)
            same(d["plan_xy"][kept,t],d["plan_xy"][kept,t-1],"uncommitted route")
            same(chosen[kept],d["skill"][kept,t-1,1],"changed without commit")
        active=live&(chosen>=0)&(d["phase"][:,t]<6)
        check(not (active&(commit<0)).any(),"unregistered start")
        target[live,t]=-1
        target[active,t]=latest[active]
    return target

def verify(stage,tag,key,d):
    n=len(d["board"]);idx=np.arange(n);side=d["side"]
    if stage!="probe":
        for k,v in rows(stage,tag).items():same(d[k],v,k)
    if stage!="hold":same(d["request"],request(key,d),"requested arm")
    active=d["active"]
    same(d["alerts"][:,-1],d["foul_counts"],"final flags")
    same(d["health"]==0,d["valid"].astype(bool),"health flags")
    check(check_peaks(d["peaks"],d["overflow"],d["health"])["capacity_clear"],"overflow")
    same(d["qpos"][:,0],d["q0"],"initial pose")
    same(d["sensors"],np.column_stack((side,1-side)),"sensor order")
    check((np.ptp(d["params"][:,0])>0)==(tag=="noise"),"physical domain")
    for k in ("qpos","cmd","car","kin","obs","tracks","maxscore","plan_xy","scores","settled_q","gold_time"):
        check(np.isfinite(d[k]).all(),"non-finite "+k)
    t=d["gold_time"]
    same(active,(t[:,None]>.15*np.arange(400)+.0005)|(t[:,None]==0.),"time to first goal")
    healthy=d["valid"].astype(bool)
    pts=scored(d["settled_q"][:,4:].reshape(n,32,3),d["colors"],d["values"])
    g=(pts[:,0]>0)+2*(pts[:,1]>0)
    same(d["score"][healthy],pts[healthy],"goal points")
    same(d["gold_mask"][healthy],g[healthy],"goal mask")
    same(d["winner"][healthy],np.where((g==1)|(g==2),g-1,-1)[healthy],"winner")
    same((g>0)[healthy],(t>0)[healthy],"finish")
    check((np.diff(d["alerts"],axis=1)>=0).all() and not d["alerts"][:,0].any(),"referee")
    for lo in range(0,n,32):
        sl=slice(lo,lo+32)
        q=d["qpos"][sl,:,4:].reshape(-1,400,32,3)
        prev=scored(q,d["colors"][sl,None],d["values"][sl,None]).any(2)
        check(not (prev&active[sl]&healthy[sl,None]).any(),"goal before stop")
    for j,t in enumerate(TIMES):
        x=d["obs"][:,t-19]
        same(d["tracks"][:,j][:,:,[0,1,4]],d["map"][:,t,0],"player tracks")
        a=d["request"][:,j]
        valid=active[:,t]&(x[:,11]>.5)&(x[:,23]<.45)&((a!=2)|allowed(x))
        same(d["action"][:,j],np.where(valid,a,0),"eligible")
        for k in range(4):
            live=active[:,t+k]
            out=motion(d["action"][:,j],k,d["native"][:,j,k],live,d["car"][:,t+k-19],d["kin"][:,t+k-19],x)
            same(out[live],d["cmd"][live,t+k,0],"motion")
    source,hits,ambiguity=visible_ids(d)
    goal=anchor(d,source)
    return goal,source[:,list(TIMES),0],dict(n=n,links=hits,ambiguous=ambiguity,anchored=int((goal>=0).sum()),
              commits=int((d["slot"]>=0).sum()),valid=int(healthy.sum()))
def prefix(a,b,t,mask=None):
    u=slice(None) if mask is None else mask
    for k in ("board","role","side","q0","params","delay","sensors","colors","values"):
        same(a[k][u],b[k][u],"reset "+k)
    fields=dict(cmd=t,qpos=t+1,alerts=t+1,active=t+1,obs=t-18,tracks=1+(t==32),car=t-18,kin=t-18,
        skill=t+1,map=t+1,seen=t+1,commits=t+1,slot=t+1,phase=t+1,plan_xy=t+1,side_step=t+1,switch=t+1)
    for k,e in fields.items():same(a[k][u,:e],b[k][u,:e],str(t)+" "+k)
    same(a["cmd"][u,t,1],b["cmd"][u,t,1],"simultaneous")
def replay(a,b,mask):
    for k in a:
        if k!="peaks":same(a[k][mask],b[k][mask],"replay "+k)
def summarize(d,goal,source):
    n=len(d["board"]);i=np.arange(n)
    own=d["foul_counts"][i,d["side"]]
    changed=np.stack([((d["native"][:,j]!=d["cmd"][:,t:t+4,0]).any(2)&d["active"][:,t:t+4]).sum(1) for j,t in enumerate(TIMES)],1)
    return dict(target=goal,source=source,command=np.stack([targets(d,t) for t in TIMES],1),
          skills=d["skill"][:,:41,1],sidestep=d["side_step"],commit=d["commits"],
          live=d["active"][:,list(TIMES)],valid=d["valid"].astype(bool),changed=changed,action=d["action"],
          request=d["request"],win=d["side"]==d["winner"],tie=d["winner"]<0,risk=(own>0).any(-1),foul=own,time=d["gold_time"])
def window(d,t):
    return np.concatenate((d["obs"][:,t-24:t-18],np.pad(d["cmd"][:,t-5:t,0],((0,0),(0,1),(0,0)))),2)
def construct(tag):
    n=8*SETS["fit"][-1]
    both=load("fit",tag,"again")
    detail={}
    detail["again"]=verify("fit",tag,"again",both)[2]
    pieces=[];futures=[];seen=[];total=0
    for key in ARMS[:-1]:
        d=load("fit",tag,key)
        goal,source,detail[key]=verify("fit",tag,key,d)
        if key=="00":a=d
        prefix(a,d,24)
        if key[1]=="0":
            parent=d
            futures.append(window(d,32));seen.append(d["tracks"][:,1])
        prefix(parent,d,32)
        rep=(d["request"]==both["request"]).all(1)
        replay(both,d,rep);total+=int(rep.sum())
        pieces.append(summarize(d,goal,source))
        print(tag,key,int(rep.sum()),detail[key],flush=True)
    check(total==n,"repeat count")
    ds={k:np.stack([u[k] for u in pieces],1) for k in pieces[0]}
    ds.update(rows("fit",tag))
    ds.update(x=window(a,24),tracks=a["tracks"][:,0],future=np.stack(futures,1),next_tracks=np.stack(seen,1),
                 noise=np.full(n,int(tag=="noise")))
    return ds,detail
def main():
    lock()
    stats={};parts=[]
    for tag in TAGS:
        data,stats[tag]=construct(tag)
        parts.append(data)
    d=join(parts)
    dest=OUT/"paired.npz"
    if dest.exists():
        with np.load(dest) as z:
            for k,v in d.items():same(v,z[k],k)
    else:np.savez_compressed(dest,**d)
    put(dest.with_suffix(".json"),dict(data=sha(dest),setup=sha(PLAN),source=sha(Path(__file__)),
         audit=stats,raw={tag:{k:read(file("fit",tag,k).with_suffix(".json"))["raw"] for k in ARMS} for tag in TAGS}))
    print("audited",len(d["board"]),int(d["valid"].all(1).sum()),len(np.unique(d["board"])))
if __name__=="__main__":main()
