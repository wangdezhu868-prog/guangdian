"""Exploratory strata specified after viewing the main aggregate. No re-fit or promotion."""
from strategy_v2.pulse_data import OUT,ROOT,read,save,digest,join,directions,events
from strategy_v2.watch_metric import estimate
import numpy as np
import sys

def load(tag):
    folder=OUT/tag
    assert digest(folder/"data.npz")==read(folder/"manifest.json")["sha"]
    with np.load(folder/"data.npz",allow_pickle=False) as d:
        s={k:d[k] for k in ("role","board","early_cmd","early_path","early_base","act","option","early_act","base","cmd","path","side","score")}
        x=d["early_x"][:,0,-1]
    with np.load(folder/"selected.npz",allow_pickle=False) as d:
        assert np.array_equal(s["board"],d["board"])
        for k in ("valid","win","alert","pol_advance","pol_old","pol_pulse","pol_joint","pol_tree","pol_hold","pol_reaction","pol_repeat","late_pulse"):
            if k in d:s[k]=d[k]
    s["observed"]=x
    s["tag"]=np.full(len(x),tag)
    return s
def evaluate(d):
    valid=(d["role"]<8)&d["valid"].all((1,2))
    g=valid&(d["act"][:,0,1]>0)
    probe=d["option"][:,0,1]
    w=d["win"][:,0,:]
    c=directions(d["cmd"][:,0])
    ev=events(d["base"][:,0,0,:2],d["path"][:,0,:,:3,:2])
    def record(mask):
        idx=np.flatnonzero(g&mask)
        if not len(idx):return dict(n=0)
        sel=w[idx].astype(float)
        act=c[idx]
        alarm=d["alert"][idx,0].astype(float)
        changes=act[:,1:]!=act[:,:1]
        a=ev[idx,:,1]
        cols=dict(n=np.ones(len(idx)),total=np.ones(len(idx)))
        for j,k in enumerate(("probe","direct","repeat"),1):
            cols[k]=sel[:,j]-sel[:,0]
        response={}
        for j,key in enumerate(("probe","direct","repeat")):
            gain=sel[:,j+1]-sel[:,0]
            z={}
            for h,lab in enumerate(("back","leave")):
                z[lab]=[dict(n=int((a[:,j,h]==b).sum()),net=int(gain[a[:,j,h]==b].sum())) for b in range(4)]
            response[key]=dict(shift=changes[:,j].sum(0).tolist(),**z)
        return dict(n=len(idx),won=sel.sum(0).tolist(),alerts=alarm.sum(0).tolist(),effect=estimate(d["board"][idx],cols),**response)
    v=d["observed"]
    strata=dict(all=g,shows=probe==2,recalls=probe==3,clears=probe==1,
                old_misses=(d["pol_old"]==0)&(d["base"][:,0,0,2]<d["base"][:,0,0,3]),
                old=d["pol_old"]>0,trigger=d["pol_pulse"]>0,looks_behind=(v[:,12]-v[:,13])<-.14)
    details={k:record(mask) for k,mask in strata.items()}
    def value(a,k="win"):
        arm=d["pol_"+a]
        return d[k][np.arange(len(arm)),arm//4,arm%4].astype(float)
    cols=dict(n=valid,total=valid)
    for k in ("old","pulse","tree","advance","joint","reaction"):
        for metric in ("win","alert"):
            cols[k+"_"+metric]=(value(k,metric)-value("hold",metric))*valid
    effects=estimate(d["board"],cols)
    chars=[]
    delta=value("advance")-value("old")
    for name,mask in [("early_gain",(d["pol_advance"]>=4)&(delta>0)),("early_loss",(d["pol_advance"]>=4)&(delta<0)),
                    ("late_gain",(d["pol_advance"]<4)&(delta>0)),("late_loss",(d["pol_advance"]<4)&(delta<0))]:
        idx=np.flatnonzero(valid&mask)
        if not len(idx):continue
        i=idx[0]
        q=dict(label=name,id=int(d["board"][i]),role=int(d["role"][i]),side=int(d["side"][i]),domain=str(d["tag"][i]),
              before=d["early_base"][i,0,2:4].tolist(),n=len(idx))
        for k in ("advance","old"):
            a,b=divmod(int(d["pol_"+k][i]),4)
            q[k]=dict(early=a,late=b,mid=d["base"][i,a,b,2:4].tolist(),final=d["score"][i,a,b].tolist(),
                 win=bool(d["win"][i,a,b]),option=int(d["option"][i,a,b]))
        chars.append(q)
    return dict(n=int(valid.sum()),exploratory_vs_hold=effects,conditions=details,cases=chars)
if __name__=="__main__":
    names=sys.argv[1:] or ["main","noise"]
    s=[load(k) for k in names]
    z=evaluate(join(s))
    z["per_environment"]={k:evaluate(d) for k,d in zip(names,s)}
    save((OUT if len(names)>1 else OUT/names[0])/"cases.json",z)
    print(z["n"],z["exploratory_vs_hold"]["old_win"])
    for k,v in z["conditions"].items():print(k,v["n"],v.get("won"))
