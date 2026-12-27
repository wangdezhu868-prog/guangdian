"""Matched outcome metrics and conditional opponent predictions. Simulator labels only."""
import numpy as np
from strategy_v2.watch_metric import estimate,auc,categorical
from strategy_v2.reserve_data import in_goal

def predictions(sample,y,tree,mask):
    q=np.flatnonzero(mask&sample["clean"])
    if not len(q):return dict(n=0)
    pair=sample["pair"][q]
    obs=pair%5
    real=pair//5
    # Simple continuation of observed motion, computed without future knowledge.
    ctx=sample["x"][q,-1]
    vx=ctx[:,4]*.9;vy=ctx[:,5]*.9
    persisted=np.where(vx*vx+vy*vy<.01,0,np.where(abs(vx)>abs(vy),np.where(vx>0,1,2),np.where(vy<0,3,4)))
    def summary(p,s,truth):
        changed=truth[:,1:]!=truth[:,:1]
        return dict(**categorical(p,truth),base=categorical(p[:,0],truth[:,0]),nchange=int(changed.sum()),eligible=changed.size,
            shift_auc=auc(s,changed),brier_change=float(((s-changed)**2).mean()),
            null=float(changed.mean()*(1-changed.mean())),persistence=float((truth==persisted[:,None]).mean()),
            majority=float(np.bincount(truth.ravel()).max()/truth.size))
    out=dict(n=len(q),time=[])
    for j in range(3):
        joint=y["pair"][q,:,j].reshape(-1,3,5,5)
        z=summary(joint.sum(-2),y["change"][q,1:,j],obs[:,:,j])
        z["counter"]=categorical(joint[:,1:].sum(-1),real[:,1:,j])
        z["joint"]=categorical(joint[:,1:].reshape(-1,2,25),pair[:,1:,j])
        if j==1:z["tree"]=summary(tree[q,:15].reshape(-1,3,5),tree[q,15:17],obs[:,:,j])
        out["time"].append(z)
    score=sample["score"][q]
    pred=y["score"][q,:score.shape[1]]*10
    out.update(mae=abs(score-pred).mean((0,1)).tolist(),zero_mae=score.mean((0,1)).tolist(),
        event_auc=[auc(pred[:,:,j],score[:,:,j]>0) for j in range(4)])
    return out

def coast(d,mask):
    u=d["ok"]&mask[:,None]
    a=d["at_stop"]
    b=d["score"]
    flip=(a!=b).any(2)
    rev=np.sign(a[:,:,0]-a[:,:,1])!=np.sign(b[:,:,0]-b[:,:,1])
    move=np.linalg.norm(d["final"]-d["stop"],axis=3)*1000.
    speed=np.linalg.norm(d["velocity"],axis=3)*1000.
    geom=in_goal(d["stop"],d["color"][:,None])
    later=in_goal(d["final"],d["color"][:,None])
    if not u.any():return dict(n=0)
    moving=(speed>5)&u[:,:,None]
    return dict(n=int(u.sum()),score_changed=int((u&flip).sum()),result_changed=int((u&rev).sum()),
        go_in=int((~geom&later)[u].sum()),go_out=int((geom&~later)[u].sum()),moving=int(moving.sum()),
        moved_mm=np.percentile(move[moving],[50,95,99,100]).tolist() if moving.any() else [],
        max_speed_mm_s=float(speed[u].max()),max_end_speed_mm_s=float(d["speed"][u].max()),
        longest_s=float(d["settled"][u].max()*.005-120),at_least_one=int((mask&(flip&u).any(1)).sum()))

def light(d):
    keys=("board","role","side","first_act","win","lead","alert","warnings","points","reg","draw","valid",
           "at_stop","score","act","mid_act")
    return {k:d[k] for k in keys}
def group(d,scope,plans,comparisons,full=False):
    total=int(scope.sum())
    r=np.arange(len(scope))
    use=scope.copy()
    for k,v in plans.items():use&=d["valid"][r,v]
    if full:use&=d["valid"].all(1)
    result=dict(total=total,n=int(use.sum()),plans={},change={})
    if not use.any():return result
    cols=dict(count=use,total=scope)
    def get(k,key):return d[k][r,plans[key]].astype(float)
    for key,a in plans.items():
        mid=np.where(a==9,0,a//3)
        actual=3*d["mid_act"][r,mid]+d["act"][r,a]
        vals={k:float(get(k,key)[use].sum()) for k in ("win","lead","points","reg","draw","alert","warnings")}
        stop=get("at_stop",key)
        end=get("score",key)
        diff=(end!=stop).any(1)
        flip=np.sign(end[:,0]-end[:,1])!=np.sign(stop[:,0]-stop[:,1])
        vals.update(order=np.bincount(actual[use].astype(int),minlength=9).tolist(),
           coast=int((diff&use).sum()),reversed=int((flip&use).sum()))
        result["plans"][key]=vals
    for a,b in comparisons:
        name=a+"_"+b
        for k in ("win","points","alert","reg","draw"):
            cols[name+"_"+k]=(get(k,a)-get(k,b))*use
        diff=cols[name+"_win"]
        moved=plans[a]!=plans[b]
        result["change"][name]=dict(n=int((use&moved).sum()),plus=int((diff>0).sum()),minus=int((diff<0).sum()),
           alarm_plus=int((cols[name+"_alert"]>0).sum()),alarm_minus=int((cols[name+"_alert"]<0).sum()))
    a,b=comparisons[0]
    for j in (0,1):
        def fill(k,p):return np.where(get("valid",k)>0,get("win",k),p)
        cols["worst_"+str(j)]=(fill(a,j)-fill(b,1-j))*scope*(plans[a]!=plans[b])
    result["effect"]=estimate(d["board"],cols)
    return result
def primary(d,scope,plans):
    return group(d,scope,{k:plans[k] for k in ("reserve","selective")},[("reserve","selective")])
def compare(d,plans):
    ext=d["role"]<8
    comps=[(k,"selective") for k in plans if k!="selective"]+[("reserve","commit"),("reserve","tree"),
            ("reserve","plain"),("reserve","relay"),("no_delivery","relay")]
    out=dict(primary=primary(d,ext,plans),selfplay=primary(d,~ext,plans))
    for k,m in (("external",ext),("internal",~ext)):
        out[k]=group(d,m,plans,comps,True)
    q=plans["reserve"]!=plans["commit"]
    out["replan"]=group(d,ext&q,{k:plans[k] for k in ("reserve","commit")},[("reserve","commit")])
    return out
