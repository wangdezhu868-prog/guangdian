"""Paired matches. One paired unit = layout, role, side. Never count terminal leaves as independent games."""
import numpy as np
from strategy_v2.watch_metric import estimate

def paths(first,full,other,late0,late1,alternates):
    # Use the exact same rollout for any common path. The other arm is used for read only after a release at 102.
    away=first!=0
    read=10*away.astype(int)
    options=dict(read=read,whole=full,repeat=read+9,selective=np.zeros_like(full),
       no_first=read+np.where(away,other,full),last_only=read+np.where(away,late1,late0),
       first_late=late0,first_mid=3*(full//3),**alternates)
    for k,v in options.items():
        assert ((v>=0)&(v<20)).all(),k
        if k!="repeat":assert ((v%10)<9).all(),k
    return options

def compare(d,options,scope,comparisons,complete=False):
    start=scope.copy()
    ids=np.arange(len(start))
    use=scope.copy()
    for path in options.values():
        use&=d["valid"][ids,path]
    if complete:use&=d["valid"].all(1)
    result=dict(total=int(start.sum()),n=int(use.sum()),plans={},changes={},effects={})
    if not use.any():return result
    cols=dict(count=use,total=start)
    def get(k,p):
        return d[k][ids,options[p]].astype(float)
    for k,path in options.items():
        stats={col:float(get(col,k)[use].sum()) for col in ("win","points","reg","draw","lead","warnings","alert","all_alert","match_alert","match_warnings","coast","reversed")}
        code=d["sequence"][ids,path]
        stats["sequence"]=np.bincount(code[use].astype(int),minlength=27).tolist()
        result["plans"][k]=stats
    for a,b in comparisons:
        diff=options[a]!=options[b]
        tag=a+"_"+b
        for k in ("win","alert","points","reg","draw","all_alert","match_alert"):
            cols[tag+"_"+k]=(get(k,a)-get(k,b))*use
        flip=cols[tag+"_win"]
        risk=cols[tag+"_alert"]
        result["changes"][tag]=dict(moved=int((use&diff).sum()),plus=int((flip>0).sum()),minus=int((flip<0).sum()),
           added=int((risk>0).sum()),cleared=int((risk<0).sum()))
        if a=="whole" and b=="read":
            chosen=options[a]
            assert np.array_equal(chosen[~diff],options["read"][~diff])
            for penalty in (0,1):
                def v(k,p):return np.where(get("valid",k)>0,get("win",k),p)
                cols["worst_"+str(penalty)]=(v(a,penalty)-v(b,1-penalty))*start*diff
    result["effects"]=estimate(d["board"],cols)
    return result

def paired(d,z,mask,a="whole",b="read"):
    return compare(d,{a:z[a],b:z[b]},mask,[(a,b)])

def domain(d,z):
    ext=d["role"]<8
    comps=[(k,"read") for k in z if k!="read"]
    comps.extend([("whole","selective"),("whole","no_first"),("whole","last_only"),("response","independent"),
                  ("response","whole"),("response","forest"),("forest","whole"),("blend","whole")])
    return dict(external=paired(d,z,ext),family=paired(d,z,~ext),
        model=paired(d,z,ext,"response","independent"),
        against_first=paired(d,z,ext,"whole","selective"),
        common=compare(d,z,ext,comps,True),selfplay=compare(d,z,~ext,comps,True))

def summary(d,z,roster):
    r=domain(d,z)
    e=r["external"]["effects"]
    r["pass"]=bool(e["whole_read_win"]["ci"][0]>0 and e["whole_read_alert"]["net"]<=0)
    r["by_role"]={name:paired(d,z,d["role"]==j) for j,name in enumerate(roster)}
    r["by_side"]=[paired(d,z,(d["role"]<8)&(d["side"]==j)) for j in (0,1)]
    r["by_first"]=[paired(d,z,(d["role"]<8)&(d["first"]==j)) for j in (0,1,2)]
    return r
